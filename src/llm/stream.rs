use serde_json::Value;

use super::{anthropic, cost_of, openai, parse_err, AttemptCost, CallError, CallErrorKind};
use crate::client::ProviderDialect;

const MAX_FRAME_BYTES: usize = 1024 * 1024;
const MAX_REPLY_BYTES: usize = 16 * 1024 * 1024;

#[derive(Default)]
struct Completion {
    text: String,
    arguments: String,
    tool: bool,
    usage: Value,
}

impl Completion {
    fn update(&mut self, data: &str, dialect: ProviderDialect) -> Result<bool, CallError> {
        if data == "[DONE]" && dialect == ProviderDialect::OpenAi {
            return Ok(true);
        }
        let value: Value = serde_json::from_str(data).map_err(|_| parse_err(None))?;
        if let Some(error) = value.get("error") {
            return match error["type"].as_str() {
                Some("overloaded_error" | "api_error" | "rate_limit_error") => Err(CallError {
                    kind: CallErrorKind::Transport,
                    retryable: true,
                    retry_after: None,
                    cost: AttemptCost::Unknown,
                }),
                _ => Err(parse_err(None)),
            };
        }
        match dialect {
            ProviderDialect::OpenAi => {
                if value["usage"].is_object() {
                    self.usage = value["usage"].clone();
                }
                self.text.push_str(
                    value["choices"][0]["delta"]["content"]
                        .as_str()
                        .unwrap_or_default(),
                );
            }
            ProviderDialect::Anthropic => match value["type"].as_str() {
                Some("message_start") => self.usage = value["message"]["usage"].clone(),
                Some("message_delta") => {
                    if let Some(output) = value["usage"]["output_tokens"].as_u64() {
                        if self.usage.is_object() {
                            self.usage["output_tokens"] = Value::from(output);
                        }
                    }
                }
                Some("content_block_start") if value["content_block"]["type"] == "tool_use" => {
                    self.tool = true;
                }
                Some("content_block_delta") => {
                    self.arguments
                        .push_str(value["delta"]["partial_json"].as_str().unwrap_or_default());
                    self.text
                        .push_str(value["delta"]["text"].as_str().unwrap_or_default());
                }
                Some("message_stop") => return Ok(true),
                _ => {}
            },
        }
        if self.text.len().saturating_add(self.arguments.len()) > MAX_REPLY_BYTES {
            return Err(parse_err(None));
        }
        Ok(false)
    }

    fn finish(self, dialect: ProviderDialect) -> (String, AttemptCost) {
        let usage = match dialect {
            ProviderDialect::Anthropic => anthropic::anthropic_usage(&self.usage),
            ProviderDialect::OpenAi => openai::openai_usage(&self.usage),
        };
        (
            if self.tool { self.arguments } else { self.text },
            cost_of(usage),
        )
    }
}

/// Consume framed SSE without setting an idle deadline between deltas.
pub async fn read(
    mut response: reqwest::Response,
    dialect: ProviderDialect,
) -> Result<(String, AttemptCost), CallError> {
    let mut completion = Completion::default();
    let mut line = Vec::new();
    let mut data = String::new();
    while let Some(chunk) = response.chunk().await.map_err(super::net_err)? {
        for bytes in chunk.split_inclusive(|byte| *byte == b'\n') {
            if line.len().saturating_add(bytes.len()) > MAX_FRAME_BYTES {
                return Err(parse_err(None));
            }
            line.extend_from_slice(bytes);
            if line.last() != Some(&b'\n') {
                continue;
            }
            let value = std::str::from_utf8(&line).map_err(|_| parse_err(None))?;
            let value = value.trim_end_matches(['\r', '\n']);
            if value.is_empty() && !data.is_empty() {
                if completion.update(&data, dialect)? {
                    return Ok(completion.finish(dialect));
                }
                data.clear();
            } else if let Some(value) = value.strip_prefix("data:") {
                if data.len().saturating_add(value.len()).saturating_add(1) > MAX_FRAME_BYTES {
                    return Err(parse_err(None));
                }
                if !data.is_empty() {
                    data.push('\n');
                }
                data.push_str(value.strip_prefix(' ').unwrap_or(value));
            }
            line.clear();
        }
    }
    Err(CallError {
        kind: CallErrorKind::Transport,
        retryable: true,
        retry_after: None,
        cost: AttemptCost::Unknown,
    })
}
