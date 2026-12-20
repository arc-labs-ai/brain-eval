//! `plan`: resolve a verb's configuration offline and print it, redacted,
//! with each value's source and the profile hash. Nothing connects and no
//! dataset is read.

use std::process::ExitCode;

use crate::cli::PlanCommand;

/// Print the plan; exit 2 naming the first refused setting.
#[must_use]
pub fn plan(command: &PlanCommand) -> ExitCode {
    let PlanCommand::Run(args) = command;
    let config = match super::resolve(args.run()) {
        Ok(config) => config,
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::from(2);
        }
    };
    let view = config.view();
    if args.json() {
        match serde_json::to_string_pretty(&view.json()) {
            Ok(json) => println!("{json}"),
            Err(error) => {
                eprintln!("error: the plan cannot be rendered as JSON: {error}");
                return ExitCode::from(1);
            }
        }
    } else {
        print!("{}", view.text());
    }
    ExitCode::SUCCESS
}
