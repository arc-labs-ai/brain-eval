//! `plan`: resolve a verb's configuration offline and print it, redacted,
//! with each value's source and the profile hash, then the selection
//! survey: how many questions the filters and answerability select from the
//! local dataset, and the smallest turn cap that answers one when none is
//! answerable. Nothing connects.

use std::path::Path;
use std::process::ExitCode;

use serde_json::json;

use crate::bench::datasets::{survey, SelectionSurvey};
use crate::cli::PlanCommand;
use crate::config::RunConfig;
use crate::engine::RunSettings;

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
    let survey = match selection_survey(&config) {
        Ok(survey) => survey,
        Err(Refusal(error)) => {
            eprintln!("error: {error}");
            return ExitCode::from(2);
        }
    };
    let view = config.view();
    if args.json() {
        let mut plan = view.json();
        plan["selection"] = survey_json(&survey);
        match serde_json::to_string_pretty(&plan) {
            Ok(json) => println!("{json}"),
            Err(error) => {
                eprintln!("error: the plan cannot be rendered as JSON: {error}");
                return ExitCode::from(1);
            }
        }
    } else {
        print!("{}", view.text());
        print!("{}", survey_text(&survey));
    }
    ExitCode::SUCCESS
}

/// A setting the survey refuses, such as answerability on a benchmark that
/// records no evidence.
struct Refusal(String);

/// The survey, or why the local dataset could not be read.
type Survey = Result<SelectionSurvey, String>;

fn selection_survey(config: &RunConfig) -> Result<Survey, Refusal> {
    let runner = RunSettings::from_config(config).map_err(|error| Refusal(error.to_string()))?;
    let benchmark = config.benchmark();
    let admission = runner.admission();
    admission
        .check(benchmark.as_ref())
        .map_err(|error| Refusal(format!("select.answerable {error}")))?;
    let path = runner.datasets_dir().unwrap_or_else(|| Path::new("."));
    Ok(survey(
        benchmark.as_ref(),
        path,
        runner.corpus_selector(),
        admission,
    )
    .map_err(|error| config.redactor().text(&error.to_string())))
}

fn survey_json(survey: &Survey) -> serde_json::Value {
    match survey {
        Ok(survey) => json!({
            "dataset_questions": survey.full_count,
            "matched": survey.matched_count,
            "unanswerable": survey.unanswerable_count,
            "smallest_turn_cap": (survey.matched_count == 0)
                .then_some(survey.smallest_cap)
                .flatten()
                .map(|cap| format!("turns:{cap}")),
        }),
        Err(reason) => json!({ "unavailable": reason }),
    }
}

fn survey_text(survey: &Survey) -> String {
    let survey = match survey {
        Ok(survey) => survey,
        Err(reason) => return format!("selection = unavailable  # {reason}\n"),
    };
    let mut lines = format!(
        "selection.dataset_questions = {}\nselection.matched = {}  # filters and answerability, before offset and limit\nselection.unanswerable = {}\n",
        survey.full_count, survey.matched_count, survey.unanswerable_count
    );
    if survey.matched_count == 0 {
        match survey.smallest_cap {
            Some(cap) => lines.push_str(&format!(
                "selection.smallest_turn_cap = turns:{cap}  # the smallest cap that answers a question\n"
            )),
            None => lines.push_str("selection.smallest_turn_cap = none  # no cap answers a question\n"),
        }
    }
    lines
}
