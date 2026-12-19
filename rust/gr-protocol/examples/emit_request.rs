// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use anyhow::{ensure, Result};
use gr_protocol::{codec::Frame, request::Request};
use std::{
    env,
    fs::{self, File},
};

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().collect();
    ensure!(
        args.len() == 3,
        "usage: emit_request input.json request.frames.json"
    );
    let input: Request = serde_json::from_slice(&fs::read(&args[1])?)?;
    let frames: Vec<_> = input.encode()?.iter().map(|f| Frame::new(f)).collect();
    serde_json::to_writer_pretty(File::create_new(&args[2])?, &frames)?;
    Ok(())
}
