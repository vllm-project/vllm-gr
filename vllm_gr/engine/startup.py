# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native startup settings shared by Python and CLI entrypoints."""

import argparse
import logging
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
from typing import Any

# A synchronous worker can identify the offline entry point without changing
# the serialized engine configuration or inferring it from the executor.
_offline_pid: ContextVar[int | None] = ContextVar("gr_offline_pid", default=None)


def building_offline_llm() -> bool:
    return _offline_pid.get() == os.getpid()


@contextmanager
def offline_llm_construction() -> Iterator[None]:
    token = _offline_pid.set(os.getpid())
    try:
        yield
    finally:
        _offline_pid.reset(token)


def configure_model_runner_default() -> None:
    """Apply the selected platform's runner default before native config creation."""
    from vllm_gr.platforms import get_current_gr_platform

    platform = get_current_gr_platform(required=False)
    default = platform.default_use_v2_model_runner
    if default is None:
        return

    value = os.environ.get("VLLM_USE_V2_MODEL_RUNNER")
    if value is None:
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = str(int(default))
        return

    normalized = value.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        # Normalize truthy spellings to "1": vLLM's env parser converts the
        # value with int(), which rejects "true"/"yes"/"on" (ValueError).
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    elif normalized in ("0", "false", "no", "off", ""):
        # Likewise normalize falsy spellings (and empty string) to "0".
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    # Any other value is left untouched so vLLM surfaces its own parse error.


def argument_parsers(parser: argparse.ArgumentParser) -> Iterator[argparse.ArgumentParser]:
    yield parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                yield from argument_parsers(child)


@lru_cache(maxsize=1)
def _native_parser() -> argparse.ArgumentParser:
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    return EngineArgs.add_cli_args(FlexibleArgumentParser(add_help=False))


def native_settings(
    document: Mapping, *, parser: argparse.ArgumentParser | None = None
) -> dict[str, Any]:
    """Use upstream CLI converters for strings, retaining typed YAML nulls/lists."""
    actions = {
        action.dest: action
        for owner in argument_parsers(parser or _native_parser())
        for action in owner._actions
    }
    result = {}
    for key, value in document.items():
        if key == "gr":
            continue
        name = key.replace("-", "_")
        if name not in actions:
            raise ValueError(f"Unknown engine configuration setting: {key}")
        action = actions[name]
        try:
            if action.type is not None:
                if isinstance(value, str):
                    value = action.type(value)
                elif isinstance(value, list) and action.nargs is not None:
                    value = [action.type(item) if isinstance(item, str) else item for item in value]
            if value is not None and action.choices is not None:
                choices = value if isinstance(value, list) else [value]
                if any(item not in action.choices for item in choices):
                    raise ValueError(f"expected one of {action.choices}")
        except (ValueError, TypeError, argparse.ArgumentTypeError) as error:
            raise ValueError(f"Invalid engine configuration setting {key}: {error}") from error
        result[name] = value
    return result


def resolve_native_settings(
    document: Mapping | None,
    overrides: Mapping[str, Any],
    *,
    explicit_fields: set[str] | None = None,
) -> dict[str, Any]:
    """Merge defaults < YAML/imports < explicit arguments, then derive defaults.

    CLI namespaces carry parser defaults too, so their explicit field set must
    be captured before parsing. An explicit value equal to a default is still
    explicit; null, false and empty lists are never dropped.
    """
    from vllm_gr.config.parser import common_engine_defaults

    supplied = native_settings(document) if document is not None else {}
    explicit = set(supplied) | (set(overrides) if explicit_fields is None else explicit_fields)
    defaults = common_engine_defaults()
    selected_overrides = {
        key: value
        for key, value in overrides.items()
        if explicit_fields is None
        or key in explicit_fields
        or key not in defaults.keys() | supplied.keys()
    }
    native_names = {action.dest for action in _native_parser()._actions}
    converted = native_settings(
        {
            key: value
            for key, value in selected_overrides.items()
            if key in native_names and isinstance(value, str)
        }
    )
    values = {**defaults, **supplied, **selected_overrides, **converted}
    model_len = values.get("max_model_len")
    budget = values.get("max_num_batched_tokens")
    if (
        "max_num_batched_tokens" not in explicit
        and values.get("enable_chunked_prefill") is False
        and type(model_len) is int
        and type(budget) is int
    ):
        values["max_num_batched_tokens"] = max(budget, model_len)
    return values


def prepare_engine_settings(
    document: Mapping | None,
    overrides: Mapping[str, Any],
    gr: Mapping | None,
    *,
    explicit_fields: set[str] | None = None,
) -> tuple[dict[str, Any], str, int | None]:
    """Prepare native arguments and a validated snapshot in an engine-owned mapping."""
    from vllm_gr.config.parser import (
        GR_CONFIG_KEY,
        gr_config_to_mapping,
        resolve_startup_config,
        validate_additional_keys,
    )
    from vllm_gr.platforms import get_current_gr_platform

    values = resolve_native_settings(document, overrides, explicit_fields=explicit_fields)
    additional = values.get("additional_config")
    if additional is not None and not isinstance(additional, Mapping):
        raise ValueError("GR startup requires mapping additional_config")
    additional = additional or {}
    validate_additional_keys(additional)
    if GR_CONFIG_KEY in additional:
        raise ValueError("Supply GR settings with gr=..., --gr-config, or --config")
    cfg, host, port = resolve_startup_config(
        document or {},
        gr,
        worker_decision_default=get_current_gr_platform(required=False).default_worker_decision
        or None,
    )
    values["additional_config"] = {**additional, GR_CONFIG_KEY: gr_config_to_mapping(cfg)}
    install_startup_arg_redaction()
    return values, host, port


def _redact_gr_settings_hot_users(value: object) -> object:
    """Return a log-safe copy of direct, nested, or CLI-block GR settings."""
    if isinstance(value, Mapping):
        user_kv = value.get("user_kv")
        if isinstance(user_kv, Mapping) and user_kv.get("hot_users") is not None:
            return {**value, "user_kv": {**user_kv, "hot_users": "***"}}
        gr = value.get("gr")
        if gr is not None:
            redacted_gr = _redact_gr_settings_hot_users(gr)
            if redacted_gr is not gr:
                return {**value, "gr": redacted_gr}
        return value
    if isinstance(value, list):
        redacted_items = [_redact_gr_settings_hot_users(item) for item in value]
        if any(new is not old for new, old in zip(redacted_items, value)):
            return redacted_items
    elif isinstance(value, tuple):
        redacted_tuple = tuple(_redact_gr_settings_hot_users(item) for item in value)
        if any(new is not old for new, old in zip(redacted_tuple, value)):
            return redacted_tuple
    return value


def _redacted_gr_field_updates(args: Mapping[str, Any]) -> dict[str, Any]:
    from vllm_gr.config.parser import GR_CONFIG_KEY

    updates: dict[str, Any] = {}
    additional = args.get("additional_config")
    if isinstance(additional, Mapping):
        gr_mapping = additional.get(GR_CONFIG_KEY)
        redacted_gr_mapping = _redact_gr_settings_hot_users(gr_mapping)
        if redacted_gr_mapping is not gr_mapping:
            updates["additional_config"] = {
                **additional,
                GR_CONFIG_KEY: redacted_gr_mapping,
            }
    raw_gr = args.get("gr")
    redacted_raw_gr = _redact_gr_settings_hot_users(raw_gr)
    if redacted_raw_gr is not raw_gr:
        updates["gr"] = redacted_raw_gr
    return updates


def _redact_gr_hot_users(args: dict[str, Any]) -> dict[str, Any]:
    """Hide configured hot-user IDs from vLLM's non-default argument log."""
    updates = _redacted_gr_field_updates(args)
    return args if not updates else {**args, **updates}


def _redact_gr_startup_argument(value: Any) -> Any:
    if not isinstance(value, argparse.Namespace):
        return value
    updates = _redacted_gr_field_updates(vars(value))
    return value if not updates else argparse.Namespace(**{**vars(value), **updates})


class _GRStartupLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not isinstance(record.args, tuple):
            return True
        redacted_args = tuple(_redact_gr_startup_argument(arg) for arg in record.args)
        if any(new is not old for new, old in zip(redacted_args, record.args)):
            record.args = redacted_args
        return True


def install_grpc_startup_log_redaction(logger: logging.Logger) -> logging.Filter:
    """Redact both GR argument copies before the gRPC launcher formats them."""
    log_filter = _GRStartupLogFilter()
    logger.addFilter(log_filter)
    return log_filter


def install_startup_arg_redaction() -> None:
    """Redact hot-user IDs when vLLM logs non-default startup arguments."""
    try:
        from vllm.entrypoints.common import startup as upstream_startup
    except ImportError:
        return

    original = getattr(upstream_startup, "redact_sensitive_args", None)
    if original is None or getattr(original, "_vllm_gr_redacts_hot_users", False):
        return

    @wraps(original)
    def redact_sensitive_args(args: dict[str, Any]) -> dict[str, Any]:
        return _redact_gr_hot_users(original(args))

    redact_sensitive_args._vllm_gr_redacts_hot_users = True  # type: ignore[attr-defined]
    upstream_startup.redact_sensitive_args = redact_sensitive_args


def validate_startup_arg_redaction() -> str | None:
    try:
        from vllm.entrypoints.common import startup as upstream_startup
    except ImportError:
        return None

    redact = getattr(upstream_startup, "redact_sensitive_args", None)
    if redact is None:
        return None
    if not getattr(redact, "_vllm_gr_redacts_hot_users", False):
        return "vllm-gr startup hot-user argument redaction is not installed"
    from vllm_gr.config.parser import GR_CONFIG_KEY

    sentinel = "vllm-gr-hot-user-redaction-probe"
    sample = {"additional_config": {GR_CONFIG_KEY: {"gr": {"user_kv": {"hot_users": [sentinel]}}}}}
    if sentinel in repr(redact(sample)):
        return "vllm-gr startup hot-user argument redaction left the configured IDs visible"
    return None
