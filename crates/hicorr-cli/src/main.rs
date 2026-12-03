//! `hicorr` -- the command line front-end.
//!
//! The binary is deliberately thin: it parses, calls [`hicorr_cli::commands::run`]
//! and turns the result into an exit code. Everything else lives in the library
//! so that it can also be driven in process -- see that crate's docs.

use std::process::ExitCode;

use clap::Parser;

use hicorr_cli::args::Cli;

fn main() -> ExitCode {
    let cli = Cli::parse();
    match hicorr_cli::commands::run(&cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            // `hicorr` prints its own name, like every other unix tool, so the
            // message survives being piped into a log alongside other programs.
            eprintln!("hicorr: {e}");
            ExitCode::FAILURE
        }
    }
}
