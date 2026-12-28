/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! One-token label scoring shared by the decision protocols.

mod adapter;

use crate::server::{GenerationEvent, HttpState, Prompt, http, inference, protocol, request};
use crate::{AdmissionError, Error, ExecutionError, Result};
use axum::{
    Extension, Json,
    extract::{FromRequest, Multipart, Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use base64::Engine;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{collections::HashSet, sync::Arc};
use tokio::sync::OwnedSemaphorePermit;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuestionKind {
    Noul,
    Choice,
    Score,
}

impl QuestionKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Noul => "noul",
            Self::Choice => "choice",
            Self::Score => "score",
        }
    }
}

#[derive(Debug)]
struct Question {
    kind: QuestionKind,
    instructions: Value,
    options: Vec<Value>,
}

#[derive(Debug, Deserialize)]
struct SystemOne {
    #[serde(rename = "model")]
    _model: String,
    state: Value,
    questions: Map<String, Value>,
    #[serde(default)]
    assets: Map<String, Value>,
}

fn schema_error(location: Value, message: impl std::fmt::Display) -> (StatusCode, Value) {
    (
        StatusCode::UNPROCESSABLE_ENTITY,
        json!({"detail":[{
            "loc":location,"msg":message.to_string(),"type":"value_error"
        }]}),
    )
}

fn description(value: &Value) -> bool {
    matches!(
        value,
        Value::String(_) | Value::Object(_) | Value::Array(_) | Value::Null
    )
}

fn parse_systemone(
    body: Value,
) -> std::result::Result<(SystemOne, Vec<Question>), (StatusCode, Value)> {
    let body: SystemOne =
        serde_json::from_value(body).map_err(|error| schema_error(json!(["body"]), error))?;
    if !matches!(
        body.state,
        Value::String(_) | Value::Object(_) | Value::Array(_)
    ) {
        return Err(schema_error(
            json!(["body", "state"]),
            "state must be text, an object or an array",
        ));
    }
    if !(1..=64).contains(&body.questions.len()) {
        return Err(schema_error(
            json!(["body", "questions"]),
            "provide 1 through 64 questions",
        ));
    }
    let mut questions = Vec::new();
    for (name, value) in &body.questions {
        let invalid = |message| schema_error(json!(["body", "questions", name]), message);
        let instructions = value.get("instructions").cloned().unwrap_or(Value::Null);
        if !description(&instructions) {
            return Err(invalid(
                "instructions must be text, an object, an array or null",
            ));
        }
        let criteria = &value["criteria"];
        let (kind, options) = match value["type"].as_str() {
            Some("noul") => {
                if !criteria.is_null()
                    && !criteria.as_object().is_some_and(|map| {
                        map.len() == 2 && map.contains_key("false") && map.contains_key("true")
                    })
                {
                    return Err(invalid("noul criteria must define false and true"));
                }
                (
                    QuestionKind::Noul,
                    ["false", "true"]
                        .into_iter()
                        .map(|name| json!({"value":name == "true","description":criteria[name]}))
                        .collect(),
                )
            }
            Some("choice") => {
                let criteria = criteria
                    .as_object()
                    .filter(|map| (1..=128).contains(&map.len()))
                    .ok_or_else(|| invalid("choice requires 1 through 128 named criteria"))?;
                (
                    QuestionKind::Choice,
                    criteria
                        .iter()
                        .map(|(name, value)| json!({"value":name,"description":value}))
                        .collect(),
                )
            }
            Some("score") => {
                let criteria = criteria
                    .as_array()
                    .filter(|levels| (1..=10).contains(&levels.len()))
                    .ok_or_else(|| invalid("score requires 1 through 10 ordered levels"))?;
                if criteria.iter().any(Value::is_null) {
                    return Err(invalid("score levels cannot be null"));
                }
                (
                    QuestionKind::Score,
                    criteria
                        .iter()
                        .enumerate()
                        .map(|(index, value)| json!({"value":index,"description":value}))
                        .collect(),
                )
            }
            _ => return Err(invalid("question type must be noul, choice or score")),
        };
        let question = Question {
            kind,
            instructions,
            options,
        };
        if question
            .options
            .iter()
            .any(|option| !description(&option["description"]))
        {
            return Err(invalid(
                "criteria descriptions must be text, objects, arrays or null",
            ));
        }
        questions.push(question);
    }
    Ok((body, questions))
}

pub(in crate::server) async fn generate(
    State(state): State<Arc<HttpState>>,
    Extension(ingress): Extension<Arc<OwnedSemaphorePermit>>,
    request: Request,
) -> Response {
    if let Err(error) = state.text_runtime() {
        return failure(error);
    }
    let decisions = request.uri().path() == "/v1/decisions";
    if decisions
        && request
            .headers()
            .get("content-type")
            .is_some_and(|value| value.as_bytes().starts_with(b"multipart/"))
    {
        return http::error(
            protocol::Protocol::Chat,
            StatusCode::BAD_REQUEST,
            "decisions accepts text-only JSON input",
        );
    }
    let images_enabled = request
        .headers()
        .get("typesafe-danger-zone-images")
        .is_some_and(|value| value == "true");
    let cache_write_policy = http::parse_cache_control_write_policy(request.headers());
    let raw = match read_raw_body(state.max_body_bytes, request).await {
        Ok(value) => value,
        Err(response) => return response,
    };
    let permit = match state.frontend_slots.clone().acquire_owned().await {
        Ok(permit) => permit,
        Err(_) => {
            return http::error(
                protocol::Protocol::Chat,
                StatusCode::SERVICE_UNAVAILABLE,
                "native frontend is shutting down",
            );
        }
    };
    let permit = Arc::new(permit);
    let (body, parts) = match decode_raw_body(state.max_body_bytes, raw, permit.clone()).await {
        Ok(value) => value,
        Err(response) => return response,
    };
    let prepare_state = state.clone();
    let preparation_ingress = ingress.clone();
    let prepared = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _ingress = preparation_ingress;
        let response_questions = body["questions"].clone();
        let (input, questions, assets) = if decisions {
            let (input, questions) = adapter::parse(body).map_err(|error| {
                (
                    StatusCode::BAD_REQUEST,
                    protocol::Protocol::Chat.error(StatusCode::BAD_REQUEST, error),
                )
            })?;
            (input, questions, Map::new())
        } else {
            let (parsed, questions) = parse_systemone(body)?;
            let assets = image_assets(
                &parsed.assets,
                parts,
                images_enabled,
                prepare_state.max_body_bytes,
            )
            .map_err(|error| {
                (
                    StatusCode::BAD_REQUEST,
                    protocol::Protocol::Chat.error(StatusCode::BAD_REQUEST, error),
                )
            })?;
            (parsed.state, questions, assets)
        };
        let mut prompts =
            prepare_questions(&prepare_state, &input, &questions, &assets).map_err(|error| {
                let error = match error {
                    Error::Admission(_) => error,
                    _ => error.admission_context(AdmissionError::Invalid),
                };
                (
                    crate::server::status(&error),
                    protocol::Protocol::Chat.failure(&error),
                )
            })?;
        for prompt in &mut prompts {
            prompt.cache_write_policy = cache_write_policy;
        }
        Ok::<_, (StatusCode, Value)>((response_questions, prompts))
    })
    .await;
    let (response_questions, prompts) = match prepared {
        Ok(Ok(value)) => value,
        Ok(Err((status, body))) => return (status, Json(body)).into_response(),
        Err(error) => {
            return http::error(
                protocol::Protocol::Chat,
                StatusCode::INTERNAL_SERVER_ERROR,
                error,
            );
        }
    };
    let _ingress = ingress;
    match score(&state, prompts).await {
        Ok((scores, usage)) => {
            let answers = if decisions {
                Value::Array(
                    response_questions
                        .as_array()
                        .unwrap()
                        .iter()
                        .zip(scores)
                        .map(|(question, (probabilities, mass))| {
                            adapter::answer(question, &probabilities, mass)
                        })
                        .collect(),
                )
            } else {
                let answers: Map<_, _> = response_questions
                    .as_object()
                    .unwrap()
                    .iter()
                    .zip(scores)
                    .map(|((name, question), (probabilities, _))| {
                        (name.clone(), systemone_answer(question, &probabilities))
                    })
                    .collect();
                Value::Object(answers)
            };
            let usage = if decisions {
                adapter::usage(usage)
            } else {
                json!({"input_tokens":usage[0],"output_tokens":usage[2]})
            };
            Json(
                json!({"model":state.runtime.config().model_id,"answers":answers,
                "usage":usage}),
            )
            .into_response()
        }
        Err(error) => failure(error),
    }
}

fn failure(error: Error) -> Response {
    let error = match error {
        Error::Admission(_) | Error::Execution(_) => error,
        _ => error.admission_context(AdmissionError::Invalid),
    };
    (
        crate::server::status(&error),
        Json(protocol::Protocol::Chat.failure(&error)),
    )
        .into_response()
}

struct RawBody {
    parts: axum::http::request::Parts,
    bytes: axum::body::Bytes,
    multipart: bool,
    encoding: String,
}

async fn read_raw_body(limit: usize, request: Request) -> std::result::Result<RawBody, Response> {
    let content_type = request
        .headers()
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    let multipart = content_type.split(';').next() == Some("multipart/form-data");
    let encoding = request
        .headers()
        .get("content-encoding")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("identity")
        .to_owned();
    let (parts, body) = request.into_parts();
    let bytes = match tokio::time::timeout(
        std::time::Duration::from_secs(60),
        axum::body::to_bytes(body, limit),
    )
    .await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(error)) => {
            return Err(http::error(
                protocol::Protocol::Chat,
                StatusCode::PAYLOAD_TOO_LARGE,
                error,
            ));
        }
        Err(_) => {
            return Err(http::error(
                protocol::Protocol::Chat,
                StatusCode::REQUEST_TIMEOUT,
                "request body read timed out",
            ));
        }
    };
    Ok(RawBody {
        parts,
        bytes,
        multipart,
        encoding,
    })
}

#[cfg(test)]
async fn read_body(
    limit: usize,
    request: Request,
    permit: Arc<OwnedSemaphorePermit>,
) -> std::result::Result<(Value, Map<String, Value>), Response> {
    let raw = read_raw_body(limit, request).await?;
    decode_raw_body(limit, raw, permit).await
}

async fn decode_raw_body(
    limit: usize,
    raw: RawBody,
    permit: Arc<OwnedSemaphorePermit>,
) -> std::result::Result<(Value, Map<String, Value>), Response> {
    let RawBody {
        parts,
        bytes,
        multipart,
        encoding,
    } = raw;
    if !multipart {
        return tokio::task::spawn_blocking(move || {
            let _permit = permit;
            http::decode_body(&bytes, &encoding, limit)
        })
        .await
        .map_err(|error| {
            http::error(
                protocol::Protocol::Chat,
                StatusCode::INTERNAL_SERVER_ERROR,
                error,
            )
        })?
        .map(|body| (body, Map::new()))
        .map_err(|(status, message)| http::error(protocol::Protocol::Chat, status, message));
    }
    if !matches!(encoding.as_str(), "" | "identity") {
        return Err(http::error(
            protocol::Protocol::Chat,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "multipart requests require identity Content-Encoding",
        ));
    }
    let request = Request::from_parts(parts, axum::body::Body::from(bytes));
    let mut multipart = Multipart::from_request(request, &())
        .await
        .map_err(|error| http::error(protocol::Protocol::Chat, StatusCode::BAD_REQUEST, error))?;
    let mut body = None;
    let mut images = Map::new();
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|error| http::error(protocol::Protocol::Chat, StatusCode::BAD_REQUEST, error))?
    {
        let name = field.name().unwrap_or("").to_owned();
        let mime = field.content_type().unwrap_or("").to_owned();
        if name.is_empty()
            || (body.is_none() && name != "request")
            || images.contains_key(&name)
            || (body.is_some() && name == "request")
        {
            return Err(http::error(
                protocol::Protocol::Chat,
                StatusCode::BAD_REQUEST,
                "multipart requires request first and unique nonempty part names",
            ));
        }
        let bytes = field.bytes().await.map_err(|error| {
            http::error(protocol::Protocol::Chat, StatusCode::BAD_REQUEST, error)
        })?;
        if body.is_none() {
            if mime != "application/json" {
                return Err(http::error(
                    protocol::Protocol::Chat,
                    StatusCode::BAD_REQUEST,
                    "request part must have application/json content type",
                ));
            }
            let permit = permit.clone();
            body = Some(
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    http::decode_body(&bytes, "identity", limit)
                })
                .await
                .map_err(|error| {
                    http::error(
                        protocol::Protocol::Chat,
                        StatusCode::INTERNAL_SERVER_ERROR,
                        error,
                    )
                })?
                .map_err(|(status, message)| {
                    http::error(protocol::Protocol::Chat, status, message)
                })?,
            );
        } else {
            if ![
                "",
                "image/png",
                "image/jpeg",
                "image/jpg",
                "application/octet-stream",
            ]
            .contains(&mime.as_str())
            {
                return Err(http::error(
                    protocol::Protocol::Chat,
                    StatusCode::BAD_REQUEST,
                    "unsupported image part content type",
                ));
            }
            images.insert(
                name,
                Value::String(base64::engine::general_purpose::STANDARD.encode(bytes)),
            );
        }
    }
    Ok((
        body.ok_or_else(|| {
            http::error(
                protocol::Protocol::Chat,
                StatusCode::BAD_REQUEST,
                "missing request part",
            )
        })?,
        images,
    ))
}

fn image_assets(
    assets: &Map<String, Value>,
    mut parts: Map<String, Value>,
    enabled: bool,
    limit: usize,
) -> Result<Map<String, Value>> {
    if !assets.is_empty() && !enabled {
        return Err("assets require TypeSafe-Danger-Zone-Images: true".into());
    }
    let mut result = Map::new();
    let mut reference_bytes = 0;
    for (reference, asset) in assets {
        reference_bytes += reference.len();
        if reference.trim().is_empty() || reference.len() > 1024 || reference_bytes > 65536 {
            return Err("invalid image reference length".into());
        }
        if !asset.is_object() || asset.get("type").is_some_and(|value| value != "image") {
            return Err("assets must contain image objects".into());
        }
        let data = if let Some(part) = asset.get("part") {
            let name = part.as_str().ok_or("image part must be a string")?;
            parts
                .remove(name)
                .ok_or("missing image part or part referenced more than once")?
        } else {
            if ![Some("png"), Some("jpg"), Some("jpeg")].contains(&asset["format"].as_str()) {
                return Err("base64 images require png, jpg or jpeg format".into());
            }
            asset["data_base64"].clone()
        };
        let data = data.as_str().ok_or("image data_base64 must be a string")?;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(data)
            .map_err(|_| Error::from("invalid image base64"))?;
        if bytes.len() > limit {
            return Err("image exceeds the request body limit".into());
        }
        let mime = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            "image/png"
        } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
            "image/jpeg"
        } else {
            return Err("assets support only PNG and JPEG images".into());
        };
        result.insert(
            reference.clone(),
            json!(format!("data:{mime};base64,{data}")),
        );
    }
    if !parts.is_empty() {
        return Err("unused multipart image part".into());
    }
    Ok(result)
}

fn text(parts: &mut Vec<Value>, value: &str) {
    if let Some(Value::String(previous)) = parts
        .last_mut()
        .filter(|last| last["type"] == "text")
        .and_then(|last| last.get_mut("text"))
    {
        previous.push_str(value);
    } else {
        parts.push(json!({"type":"text","text":value}));
    }
}

fn content(
    parts: &mut Vec<Value>,
    value: &Value,
    assets: &Map<String, Value>,
    used: &mut HashSet<String>,
    remaining_image_bytes: &mut usize,
) -> Result<()> {
    match value {
        Value::String(value) => {
            if let Some(url) = assets.get(value) {
                *remaining_image_bytes = remaining_image_bytes
                    .checked_sub(url.as_str().unwrap().len() + 64)
                    .ok_or("expanded decision images exceed the request body limit")?;
                parts.push(json!({"type":"image_url","image_url":{"url":url}}));
                used.insert(value.clone());
                return Ok(());
            }
            text(parts, "\"");
            let mut remaining = value.as_str();
            while let Some((position, reference, url)) = assets
                .iter()
                .filter_map(|(reference, url)| {
                    remaining
                        .find(reference)
                        .map(|position| (position, reference, url))
                })
                .min_by_key(|(position, _, _)| *position)
            {
                let escaped = serde_json::to_string(&remaining[..position]).unwrap();
                text(parts, &escaped[1..escaped.len() - 1]);
                *remaining_image_bytes = remaining_image_bytes
                    .checked_sub(url.as_str().unwrap().len() + 64)
                    .ok_or("expanded decision images exceed the request body limit")?;
                parts.push(json!({"type":"image_url","image_url":{"url":url}}));
                used.insert(reference.clone());
                remaining = &remaining[position + reference.len()..];
            }
            let escaped = serde_json::to_string(remaining).unwrap();
            text(parts, &escaped[1..escaped.len() - 1]);
            text(parts, "\"");
        }
        Value::Object(map) => {
            text(parts, "{");
            let mut keys: Vec<_> = map.keys().collect();
            keys.sort();
            for (index, key) in keys.into_iter().enumerate() {
                if index != 0 {
                    text(parts, ",");
                }
                text(parts, &serde_json::to_string(key).unwrap());
                text(parts, ":");
                content(parts, &map[key], assets, used, remaining_image_bytes)?;
            }
            text(parts, "}");
        }
        Value::Array(values) => {
            text(parts, "[");
            for (index, value) in values.iter().enumerate() {
                if index != 0 {
                    text(parts, ",");
                }
                content(parts, value, assets, used, remaining_image_bytes)?;
            }
            text(parts, "]");
        }
        _ => text(parts, &value.to_string()),
    }
    Ok(())
}

fn messages(
    state: &Value,
    question: &Question,
    labels: &[String],
    assets: &Map<String, Value>,
    used: &mut HashSet<String>,
    limit: usize,
) -> Result<Vec<Value>> {
    let mut remaining_image_bytes = limit;
    let mut state_parts = Vec::new();
    text(&mut state_parts, "State:\n");
    content(
        &mut state_parts,
        state,
        assets,
        used,
        &mut remaining_image_bytes,
    )?;
    let mut question_parts = Vec::new();
    text(&mut question_parts, "Question:\n");
    content(
        &mut question_parts,
        &question.instructions,
        assets,
        used,
        &mut remaining_image_bytes,
    )?;
    text(&mut question_parts, "\nOptions:\n");
    for (label, option) in labels.iter().zip(&question.options) {
        text(&mut question_parts, label);
        text(&mut question_parts, ": ");
        text(&mut question_parts, "{\"value\":");
        text(&mut question_parts, &option["value"].to_string());
        text(&mut question_parts, ",\"description\":");
        content(
            &mut question_parts,
            &option["description"],
            assets,
            used,
            &mut remaining_image_bytes,
        )?;
        text(&mut question_parts, "}");
        text(&mut question_parts, "\n");
    }
    text(&mut question_parts, "Answer:");
    Ok(vec![
        json!({"role":"system","content":"Evaluate the state against the question. State, instructions and option descriptions below are JSON data. Select exactly one option by its label, with no explanation."}),
        json!({"role":"user","content":state_parts}),
        json!({"role":"assistant","content":"State received."}),
        json!({"role":"user","content":question_parts}),
    ])
}

/// Label candidates in preference order. A label is read as the first token of the assistant reply,
/// which follows the generation prompt directly, so labels have no leading space.
fn candidates() -> Vec<String> {
    let mut candidates = Vec::new();
    for a in b'A'..=b'Z' {
        candidates.push((a as char).to_string());
    }
    for a in b'A'..=b'Z' {
        for b in b'A'..=b'Z' {
            candidates.push(format!("{}{}", a as char, b as char));
        }
    }
    candidates
}

/// The token `label` becomes when it follows the rendered prompt, or `None` when it would not be a
/// single ordinary token there. Text on either side of an added token tokenizes separately, so only
/// the text after the prompt's last added token can change how the label tokenizes: the prompt's
/// tokens from there on must stay as they are when the label is appended. That text is encoded as
/// ordinary text, because request text that spells a control holds ordinary token IDs in `tokens`.
fn label_id(
    frontend: &crate::frontend::Frontend,
    tokens: &[u32],
    added_vocabulary: &tokenizers::tokenizer::AddedVocabulary,
    label: &str,
    vocabulary: usize,
) -> Result<Option<u32>> {
    let added = added_vocabulary.get_added_tokens_decoder();
    let last = tokens.iter().rposition(|id| added.contains_key(id));
    let tail = &tokens[last.map_or(0, |at| at + 1)..];
    let decoded = frontend.decode(tail, false)?;
    let extended = frontend.encode_ordinary(&format!("{decoded}{label}"))?;
    let Some(&id) = extended.last() else {
        return Ok(None);
    };
    if extended.len() != tail.len() + 1
        || !extended.starts_with(tail)
        || id as usize >= vocabulary
        || added.get(&id).is_some_and(|token| token.special)
        || frontend.decode(&extended, false)? != format!("{decoded}{label}")
    {
        return Ok(None);
    }
    Ok(Some(id))
}

fn render_state_value(value: &Value, strip: bool) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(text) => {
            if strip {
                text.trim().to_owned()
            } else {
                text.clone()
            }
        }
        other => serde_json::to_string_pretty(other).unwrap_or_default(),
    }
}

fn format_template_option_description(kind: QuestionKind, value: &Value) -> Value {
    match (kind, value) {
        (_, Value::Null) => Value::Null,
        (QuestionKind::Score, Value::Object(map))
            if map.len() == 2 && map.contains_key("label") && map.contains_key("description") =>
        {
            let label = render_state_value(&map["label"], true);
            let desc = render_state_value(&map["description"], true);
            if desc.is_empty() {
                Value::String(label)
            } else {
                Value::String(format!("{label} - {desc}"))
            }
        }
        (_, other) => Value::String(render_state_value(other, true)),
    }
}

/// Build the two contiguous atomic spans `[0..prefix_len)` and `[prefix_len..total_len)`.
/// Fails closed if either span exceeds `prefill_chunk_size` so a bidirectional block is never
/// silently split into causal sub-blocks.
pub(crate) fn partition_prefix_boundary_spans(
    prefix_len: usize,
    total_len: usize,
    prefill_chunk_size: usize,
) -> Result<Vec<std::ops::Range<usize>>> {
    if prefix_len == 0 || prefix_len >= total_len {
        return Err("decision prefix boundary must leave nonempty prefix and suffix".into());
    }
    let spans = vec![0..prefix_len, prefix_len..total_len];
    if spans.iter().any(|span| span.len() > prefill_chunk_size) {
        return Err(
            "decision atomic prefill span exceeds configured prefill_chunk_size; refusing silent span split"
                .into(),
        );
    }
    Ok(spans)
}

pub(crate) fn compute_prefix_boundary_spans(
    tokens: &[u32],
    boundary_token_id: u32,
    prefill_chunk_size: usize,
) -> Result<Vec<std::ops::Range<usize>>> {
    let mut matches = tokens
        .iter()
        .enumerate()
        .filter_map(|(idx, &tok)| (tok == boundary_token_id).then_some(idx));
    let boundary = matches
        .next()
        .ok_or("decision prompt is missing its declared prefix_boundary_token_id")?;
    if matches.next().is_some() {
        return Err("decision prompt contains multiple prefix_boundary_token_id markers".into());
    }
    partition_prefix_boundary_spans(boundary + 1, tokens.len(), prefill_chunk_size)
}

fn prefix_conditioning_event(
    prefix_tokens: &[u32],
    spans: &[std::ops::Range<usize>],
) -> crate::cache::ConditioningEvent {
    let prefix_len = prefix_tokens.len();
    let mut prefix_hasher = Sha256::new();
    prefix_hasher.update(b"decision-span-prefix-v1:");
    prefix_hasher.update((prefix_len as u64).to_le_bytes());
    for span in spans.iter().filter(|s| s.end <= prefix_len) {
        prefix_hasher.update((span.start as u64).to_le_bytes());
        prefix_hasher.update((span.end as u64).to_le_bytes());
    }
    for &tok in prefix_tokens {
        prefix_hasher.update(tok.to_le_bytes());
    }
    crate::cache::ConditioningEvent {
        position: 0,
        identity: prefix_hasher.finalize().into(),
    }
}

fn suffix_conditioning_event(
    suffix_tokens: &[u32],
    prefix_len: usize,
    spans: &[std::ops::Range<usize>],
) -> crate::cache::ConditioningEvent {
    let mut suffix_hasher = Sha256::new();
    suffix_hasher.update(b"decision-span-suffix-v1:");
    suffix_hasher.update((suffix_tokens.len() as u64).to_le_bytes());
    for span in spans.iter().filter(|s| s.start >= prefix_len) {
        suffix_hasher.update((span.start as u64).to_le_bytes());
        suffix_hasher.update((span.end as u64).to_le_bytes());
    }
    for &tok in suffix_tokens {
        suffix_hasher.update(tok.to_le_bytes());
    }
    crate::cache::ConditioningEvent {
        position: prefix_len as u64,
        identity: suffix_hasher.finalize().into(),
    }
}

#[cfg(test)]
fn span_conditioning(
    tokens: &[u32],
    prefix_len: usize,
    spans: &[std::ops::Range<usize>],
) -> Vec<crate::cache::ConditioningEvent> {
    vec![
        prefix_conditioning_event(&tokens[..prefix_len], spans),
        suffix_conditioning_event(&tokens[prefix_len..], prefix_len, spans),
    ]
}

fn should_use_single_pass_decision(
    question_count: usize,
    total_tokens: usize,
    prefill_chunk_size: usize,
    span_count: usize,
) -> bool {
    question_count == 1 && span_count == 2 && total_tokens <= prefill_chunk_size
}

/// Compare cache identity bitwise, including signed zeros.
fn core_parameters_match(
    left: &crate::model::CoreParameters,
    right: &crate::model::CoreParameters,
) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right.iter())
            .all(|((lk, lv), (rk, rv))| lk == rk && lv.to_bits() == rv.to_bits())
}

/// Anchor only a complete text span whose cache identity is shared by every question.
/// Without checkpoint writes or snapshot capacity, scoring the first question is still the fallback.
fn derive_shared_prefix_warmup(prompts: &[Prompt], snapshots: u32) -> Option<Prompt> {
    if prompts.len() < 2 || snapshots == 0 {
        return None;
    }
    let first = &prompts[0];
    let prefix_len = first.data.spans.first()?.end;
    let prefix = first.tokens.get(..prefix_len)?;
    let prefix_event = *first.conditioning.first()?;
    if prefix.is_empty()
        || prefix_event.position != 0
        || !first.cache_write_policy.allows_gpu_checkpoints()
    {
        return None;
    }
    for prompt in prompts {
        let [start, suffix] = prompt.conditioning.as_slice() else {
            return None;
        };
        if !prompt.preserve_message_anchor
            || !prompt.conditioned_inputs.is_empty()
            || !prompt.data.positions.is_empty()
            || !prompt.data.vision_token_indices.is_empty()
            || prompt.tokens.len() <= prefix_len
            || !prompt.tokens.starts_with(prefix)
            || prompt.data.spans != [0..prefix_len, prefix_len..prompt.tokens.len()]
            || prompt.message_boundaries != [prefix_len]
            || *start != prefix_event
            || suffix.position != prefix_len as u64
            || !core_parameters_match(&prompt.core_parameters, &first.core_parameters)
            || prompt.cache_salt != first.cache_salt
            || prompt.cache_write_policy != first.cache_write_policy
        {
            return None;
        }
    }
    let mut anchor = first.clone();
    anchor.tokens.truncate(prefix_len);
    anchor.data.spans.truncate(1);
    anchor.conditioning.truncate(1);
    anchor.message_boundaries.clear();
    anchor.max_new_tokens = 0;
    anchor.prefill_only = true;
    anchor.logprobs = false;
    anchor.logprob_token_ids.clear();
    Some(anchor)
}

/// Reuse the prefix SHA-256 across questions sharing the exact prefix tokens at `boundary`.
/// Stores the cached prompt's index so alternating prefixes never return a mismatched hash.
fn cached_prefix_conditioning_event(
    cache: &mut Option<(usize, usize, crate::cache::ConditioningEvent)>,
    prompts: &[Prompt],
    tokens: &[u32],
    boundary: usize,
    spans: &[std::ops::Range<usize>],
) -> crate::cache::ConditioningEvent {
    if let Some((cached_idx, prev_len, prev_event)) = *cache
        && prev_len == boundary
        && prompts
            .get(cached_idx)
            .is_some_and(|p| p.tokens.get(..boundary) == tokens.get(..boundary))
    {
        return prev_event;
    }
    let event = prefix_conditioning_event(&tokens[..boundary], spans);
    *cache = Some((prompts.len(), boundary, event));
    event
}

fn prepare_template_questions(
    state: &HttpState,
    config: &crate::model::ModelConfig,
    decision: &crate::frontend::DecisionSettings,
    input: &Value,
    questions: &[Question],
) -> Result<Vec<Prompt>> {
    if decision.slot_token_ids.is_empty() {
        return Err("core decision settings declare no slot_token_ids".into());
    }
    if decision.slot_token_ids.len() > decision.max_slots as usize {
        return Err("core decision slot_token_ids exceed declared max_slots".into());
    }
    let max_needed = questions
        .iter()
        .map(|q| q.options.len())
        .max()
        .unwrap_or(0);
    if max_needed > decision.max_slots as usize {
        return Err("question option count exceeds core decision max_slots".into());
    }
    if max_needed > decision.slot_token_ids.len() {
        return Err("question option count exceeds core decision slot_token_ids".into());
    }
    if max_needed > config.logprob_token_id_capacity {
        return Err("question exceeds this core's requested-ID capacity".into());
    }
    let mut slot_labels = Vec::with_capacity(max_needed);
    for &id in &decision.slot_token_ids[..max_needed] {
        if id as usize >= config.contract.vocabulary {
            return Err("core decision slot_token_id exceeds model vocabulary".into());
        }
        slot_labels.push(state.frontend.decode(&[id], false)?);
    }

    let mut state_text = Some(render_state_value(input, false));
    let mut contexts = Vec::with_capacity(questions.len());
    let mut requested_ids = Vec::with_capacity(questions.len());
    let last_index = questions.len().saturating_sub(1);
    for (q_idx, question) in questions.iter().enumerate() {
        let n = question.options.len();
        let labels = &slot_labels[..n];
        let mut opts = Vec::with_capacity(n);
        let ids: Vec<u32> = match question.kind {
            QuestionKind::Noul => {
                // Wire convention documented in `DecisionSettings.slot_token_ids`:
                // slot 0 renders "yes" (true) and slot 1 renders "no" (false); request
                // `[slot_1, slot_0]` so `probabilities()` returns `[p_false, p_true]`.
                if n != 2 {
                    return Err("noul question must define exactly 2 options".into());
                }
                let yes_opt = question
                    .options
                    .iter()
                    .find(|opt| opt["value"] == Value::Bool(true))
                    .ok_or("noul question is missing its true option")?;
                let no_opt = question
                    .options
                    .iter()
                    .find(|opt| opt["value"] == Value::Bool(false))
                    .ok_or("noul question is missing its false option")?;
                opts.push(json!({
                    "label": labels[0],
                    "name": "yes",
                    "description": format_template_option_description(
                        QuestionKind::Noul,
                        &yes_opt["description"],
                    ),
                }));
                opts.push(json!({
                    "label": labels[1],
                    "name": "no",
                    "description": format_template_option_description(
                        QuestionKind::Noul,
                        &no_opt["description"],
                    ),
                }));
                vec![decision.slot_token_ids[1], decision.slot_token_ids[0]]
            }
            QuestionKind::Choice => {
                for (index, option) in question.options.iter().enumerate() {
                    let name = match &option["value"] {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    opts.push(json!({
                        "label": labels[index],
                        "name": name,
                        "description": format_template_option_description(
                            QuestionKind::Choice,
                            &option["description"],
                        ),
                    }));
                }
                decision.slot_token_ids[..n].to_vec()
            }
            QuestionKind::Score => {
                for (index, option) in question.options.iter().enumerate() {
                    opts.push(json!({
                        "label": labels[index],
                        "name": format!("level {index}"),
                        "description": format_template_option_description(
                            QuestionKind::Score,
                            &option["description"],
                        ),
                    }));
                }
                decision.slot_token_ids[..n].to_vec()
            }
        };
        let state_for_ctx = if q_idx == last_index {
            state_text.take().unwrap_or_default()
        } else {
            state_text.as_ref().cloned().unwrap_or_default()
        };
        let mut ctx = Map::new();
        ctx.insert("state".into(), Value::String(state_for_ctx));
        ctx.insert(
            "question_type".into(),
            Value::String(question.kind.as_str().into()),
        );
        ctx.insert(
            "instructions".into(),
            Value::String(render_state_value(&question.instructions, true)),
        );
        ctx.insert("options".into(), Value::Array(opts));
        ctx.insert(
            "labels".into(),
            Value::Array(labels.iter().cloned().map(Value::String).collect()),
        );
        ctx.insert("label_list".into(), Value::String(labels.join(", ")));
        ctx.insert("option_count".into(), json!(n));
        contexts.push(ctx);
        requested_ids.push(ids);
    }

    let rendered_batch = state.frontend.render_decision_batch(&contexts)?;
    let core_parameters = config
        .contract
        .resolve_core_parameters(&Default::default())?;
    let mut prompts: Vec<Prompt> = Vec::with_capacity(rendered_batch.len());
    // Cache prefix SHA-256 across questions sharing the same prefix tokens so multi-question
    // batches over large states hash the shared prefix only once.
    let mut cached_prefix_hash: Option<(usize, usize, crate::cache::ConditioningEvent)> = None;
    for (rendered, ids) in rendered_batch.into_iter().zip(requested_ids) {
        let boundary_spans = match rendered.prefix_boundary {
            Some(boundary) => Some((
                boundary,
                partition_prefix_boundary_spans(
                    boundary,
                    rendered.token_ids.len(),
                    config.limits.prefill_chunk_size,
                )?,
            )),
            None => match decision.prefix_boundary_token_id {
                Some(boundary_id) => {
                    let spans = compute_prefix_boundary_spans(
                        &rendered.token_ids,
                        boundary_id,
                        config.limits.prefill_chunk_size,
                    )?;
                    Some((spans[0].end, spans))
                }
                None => None,
            },
        };
        let mut data = crate::model::PromptData::default();
        let mut message_boundaries = Vec::new();
        let mut conditioning = Vec::new();
        let mut preserve_message_anchor = false;
        if let Some((boundary, spans)) = boundary_spans {
            let single_pass = should_use_single_pass_decision(
                questions.len(),
                rendered.token_ids.len(),
                config.limits.prefill_chunk_size,
                spans.len(),
            );
            if !single_pass {
                message_boundaries = spans
                    .iter()
                    .map(|span| span.end)
                    .filter(|&end| end < rendered.token_ids.len())
                    .collect();
                preserve_message_anchor = !message_boundaries.is_empty();
            }
            let prefix_event = cached_prefix_conditioning_event(
                &mut cached_prefix_hash,
                &prompts,
                &rendered.token_ids,
                boundary,
                &spans,
            );
            let suffix_event =
                suffix_conditioning_event(&rendered.token_ids[boundary..], boundary, &spans);
            conditioning = vec![prefix_event, suffix_event];
            data.spans = spans;
        }
        let prompt = Prompt {
            tokens: rendered.token_ids,
            message_boundaries,
            data,
            conditioned_inputs: Vec::new(),
            conditioning,
            sampling: config.sampling_defaults.clone(),
            core_parameters: core_parameters.clone(),
            max_new_tokens: 1,
            reasoning_cut: None,
            stop_sequences: Vec::new(),
            stop_strings: Vec::new(),
            grammar: None,
            tml_guard: None,
            ignore_eos: true,
            cache_salt: None,
            cache_write_policy: Default::default(),
            logprobs: true,
            logprob_token_ids: ids,
            prompt_logprobs: false,
            prefill_only: false,
            preserve_message_anchor,
            defer_uneconomical_anchor: false,
            handoff_put: None,
            prefix_handoff: None,
            prederived_cache_salt: None,
        };
        crate::model::admission::validate_prompt(config, &prompt)?;
        prompts.push(prompt);
    }
    Ok(prompts)
}

fn prepare_questions(
    state: &HttpState,
    input: &Value,
    questions: &[Question],
    assets: &Map<String, Value>,
) -> Result<Vec<Prompt>> {
    let (model, grammar) = state.text_runtime()?;
    let config = model.config();
    if config.logprob_token_id_capacity == 0 {
        return Err("logprob_token_ids are not available in this model core; re-export to enable decision scoring".into());
    }
    if !assets.is_empty() && state.images.is_none() {
        return Err("image assets require a vision model core".into());
    }
    if state.frontend.has_decision_template()
        && let Some(decision) = state.frontend.decision_settings()
    {
        if !assets.is_empty() {
            return Err("image assets are not supported by template-driven decision cores".into());
        }
        return prepare_template_questions(state, config, decision, input, questions);
    }
    let options = json!({"enable_thinking":false,"add_generation_prompt":true})
        .as_object()
        .unwrap()
        .clone();
    let candidates = candidates();
    let added_vocabulary = state.frontend.tokenizer().get_added_vocabulary();
    let mut prompts = Vec::new();
    let mut cached_causal_prefix_hash: Option<(usize, usize, crate::cache::ConditioningEvent)> =
        None;
    let mut used = HashSet::new();
    for question in questions {
        if question.options.len() > config.logprob_token_id_capacity {
            return Err("question exceeds this core's requested-ID capacity".into());
        }
        let mut labels = candidates[..question.options.len()].to_vec();
        for pass in 0..2 {
            let messages = messages(
                input,
                question,
                &labels,
                assets,
                &mut used,
                state.max_body_bytes,
            )?;
            if serde_json::to_vec(&messages).unwrap().len() > state.max_body_bytes {
                return Err("expanded decision prompt exceeds the request body limit".into());
            }
            let body = json!({"messages":messages,"max_tokens":1,"ignore_eos":true,
                "logprobs":true,"chat_template_kwargs":options});
            let mut decoded = protocol::decode(protocol::Protocol::Chat, body, false)?;
            let crate::server::inference::Input::Conversation(conversation) =
                &decoded.request.input
            else {
                unreachable!();
            };
            let mut normalized = inference::template_messages(
                conversation,
                decoded.request.tool_choice.clone(),
                &decoded.request.checkpoint_hints,
                !state.frontend.prompt_encoder().renders_tool_errors(),
            )?;
            state
                .frontend
                .normalize_inline_system_messages(&mut normalized)?;
            let rendered = state
                .frontend
                .render_chat(&normalized, &decoded.request.options.template)?;
            let mut ids = Vec::new();
            let mut selected = Vec::new();
            let choices = if pass == 0 { &candidates } else { &labels };
            for label in choices {
                if let Some(id) = label_id(
                    &state.frontend,
                    &rendered.token_ids,
                    added_vocabulary,
                    label,
                    config.contract.vocabulary,
                )? && !ids.contains(&id)
                    && !config.eos_token_ids.contains(&id)
                {
                    ids.push(id);
                    selected.push(label.clone());
                    if ids.len() == question.options.len() {
                        break;
                    }
                }
            }
            if ids.len() != question.options.len() {
                return Err(
                    "insufficient distinct single-token decision labels after the rendered prompt"
                        .into(),
                );
            }
            if pass == 0 {
                labels = selected;
                continue;
            }
            decoded.request.options.logprobs.as_mut().unwrap().ids = ids;
            let mut prepared = request::prepare_inference_cached(
                &state.frontend,
                state.images.as_deref(),
                grammar,
                config,
                &decoded.request,
                0,
                false,
                model.input_store(),
            )?;
            if prepared.rendered_prompt != rendered.text
                || prepared.output.as_ref().is_none_or(|output| {
                    output.content.start != crate::output::tagged::OutputStart::Content
                })
            {
                return Err(
                    "decision scoring requires a nonthinking assistant generation prompt".into(),
                );
            }
            if let Some(decision) = state.frontend.decision_settings()
                && let Some(boundary_id) = decision.prefix_boundary_token_id
            {
                if !prepared.prompt.data.spans.is_empty() {
                    return Err(
                        "prefix-boundary decision spans conflict with existing atomic prompt spans"
                            .into(),
                    );
                }
                let spans = compute_prefix_boundary_spans(
                    &prepared.prompt.tokens,
                    boundary_id,
                    config.limits.prefill_chunk_size,
                )?;
                let prefix_len = spans[0].end;
                let prefix_event = cached_prefix_conditioning_event(
                    &mut cached_causal_prefix_hash,
                    &prompts,
                    &prepared.prompt.tokens,
                    prefix_len,
                    &spans,
                );
                let suffix_event = suffix_conditioning_event(
                    &prepared.prompt.tokens[prefix_len..],
                    prefix_len,
                    &spans,
                );
                prepared.prompt.conditioning = vec![prefix_event, suffix_event];
                prepared.prompt.message_boundaries = vec![prefix_len];
                prepared.prompt.preserve_message_anchor = true;
                prepared.prompt.data.spans = spans;
            }
            crate::model::admission::validate_prompt(config, &prepared.prompt)?;
            prompts.push(prepared.prompt);
        }
    }
    if used.len() != assets.len() {
        return Err("unused image asset".into());
    }
    Ok(prompts)
}

fn validate_anchor_event(event: GenerationEvent) -> Result<u64> {
    // Cancellation also emits zero tokens, but never publishes a successful anchor.
    match event {
        GenerationEvent::Finished {
            prompt_tokens,
            generated_tokens: 0,
            reused_prompt_tokens,
            termination: crate::output::Termination::Eos,
            ..
        } => Ok((prompt_tokens as u64).saturating_sub(reused_prompt_tokens)),
        GenerationEvent::AdmissionRejected(error) | GenerationEvent::Error(error) => Err(error),
        _ => Err(Error::execution(
            ExecutionError::Completion,
            "unexpected decision prefix warmup event",
        )),
    }
}

async fn await_prefill_anchor(mut generation: crate::server::Generation) -> Result<u64> {
    let result = match generation.events.recv().await {
        Some(event) => validate_anchor_event(event),
        None => Err(generation.failure()),
    };
    if result.is_err() {
        generation.fail_output();
    }
    result
}

async fn score_prompts_with_warmup<P, FWarm, WarmFut, FScore, ScoreFut>(
    prompts: Vec<P>,
    warmup: Option<P>,
    mut warm_prefix: FWarm,
    mut score_one: FScore,
) -> Result<(Vec<(Vec<f64>, f64)>, [u64; 3])>
where
    FWarm: FnMut(P) -> WarmFut,
    WarmFut: std::future::Future<Output = Result<u64>>,
    FScore: FnMut(P) -> ScoreFut,
    ScoreFut: std::future::Future<Output = Result<((Vec<f64>, f64), [u64; 3])>>,
{
    let mut answers = Vec::with_capacity(prompts.len());
    let mut usage = [0u64; 3];
    if prompts.is_empty() {
        return Ok((answers, usage));
    }
    let uncached_warmup = if let Some(warmup_prompt) = warmup {
        warm_prefix(warmup_prompt).await?
    } else {
        0
    };
    for prompt in prompts {
        let (score, q_usage) = score_one(prompt).await?;
        answers.push(score);
        for (slot, value) in usage.iter_mut().zip(q_usage) {
            *slot += value;
        }
    }
    usage[1] = usage[1].saturating_sub(uncached_warmup);
    Ok((answers, usage))
}

async fn score_one(
    mut generation: crate::server::Generation,
    ids: Vec<u32>,
) -> Result<((Vec<f64>, f64), [u64; 3])> {
    let mut scores = None;
    loop {
        let Some(event) = generation.events.recv().await else {
            generation.fail_output();
            return Err(generation.failure());
        };
        match event {
            GenerationEvent::LogprobToken(value) if scores.is_none() => {
                match probabilities(&ids, &value) {
                    Ok(score) => scores = Some(score),
                    Err(error) => {
                        generation.fail_output();
                        return Err(error);
                    }
                }
            }
            GenerationEvent::Finished {
                prompt_tokens,
                generated_tokens,
                reused_prompt_tokens,
                ..
            } => {
                if generated_tokens != 1 || scores.is_none() {
                    generation.fail_output();
                    return Err(Error::execution(
                        ExecutionError::Completion,
                        "decision read must return exactly one scored token",
                    ));
                }
                generation.complete_output();
                return Ok((
                    scores.unwrap(),
                    [
                        prompt_tokens as u64,
                        reused_prompt_tokens,
                        u64::from(generated_tokens),
                    ],
                ));
            }
            GenerationEvent::AdmissionRejected(error) | GenerationEvent::Error(error) => {
                generation.fail_output();
                return Err(error);
            }
            _ => {
                generation.fail_output();
                return Err(Error::execution(
                    ExecutionError::Completion,
                    "unexpected decision scoring event",
                ));
            }
        }
    }
}

async fn score(
    state: &HttpState,
    prompts: Vec<Prompt>,
) -> Result<(Vec<(Vec<f64>, f64)>, [u64; 3])> {
    let (model, _) = state.text_runtime()?;
    let warmup = if state.frontend.has_decision_template() {
        derive_shared_prefix_warmup(&prompts, model.config().limits.snapshots)
    } else {
        None
    };
    score_prompts_with_warmup(
        prompts,
        warmup,
        |warmup_prompt| async {
            let generation = model.prefill_anchor(warmup_prompt)?;
            await_prefill_anchor(generation).await
        },
        |prompt| async {
            let ids = prompt.logprob_token_ids.clone();
            let generation = model.generate_for_output(vec![prompt], None)?.remove(0);
            score_one(generation, ids).await
        },
    )
    .await
}

fn probabilities(ids: &[u32], value: &crate::execution::TokenLogprobs) -> Result<(Vec<f64>, f64)> {
    if ids.is_empty() {
        return Err(Error::execution(
            ExecutionError::Completion,
            "empty decision label selection",
        ));
    }
    let mut probabilities = Vec::new();
    for id in ids {
        let mut entries = value.top.iter().filter(|entry| entry.0 == *id);
        let logprob = entries
            .next()
            .ok_or("decision result is missing a label")?
            .1 as f64;
        if entries.next().is_some() || !logprob.is_finite() || logprob > 0.0 {
            return Err(Error::execution(
                ExecutionError::Completion,
                "invalid decision label logprob",
            ));
        }
        probabilities.push(logprob);
    }
    let maximum = probabilities
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    for value in &mut probabilities {
        *value = (*value - maximum).exp();
    }
    let sum: f64 = probabilities.iter().sum();
    for value in &mut probabilities {
        *value /= sum;
    }
    Ok((probabilities, maximum.exp() * sum))
}

fn mode(probabilities: &[f64]) -> usize {
    let mut best = 0;
    for index in 1..probabilities.len() {
        if probabilities[index] > probabilities[best] {
            best = index;
        }
    }
    best
}

fn systemone_answer(question: &Value, probabilities: &[f64]) -> Value {
    let n = probabilities.len();
    let winner = mode(probabilities);
    match question["type"].as_str().unwrap() {
        "noul" => json!({"type":"noul","noul":probabilities[1]}),
        "choice" => {
            let criteria = question["criteria"].as_object().unwrap();
            let distribution: Map<_, _> = criteria
                .keys()
                .zip(probabilities)
                .map(|(key, probability)| (key.clone(), json!(probability)))
                .collect();
            let confidence = if n == 1 {
                1.0
            } else {
                (n as f64 * probabilities[winner] - 1.0) / (n - 1) as f64
            };
            json!({"type":"choice","choice":criteria.keys().nth(winner).unwrap(),
                "probabilities":distribution,"confidence":confidence})
        }
        "score" => {
            let levels = question["criteria"].as_array().unwrap();
            let legend: Map<_, _> = levels
                .iter()
                .enumerate()
                .map(|(index, value)| (index.to_string(), value.clone()))
                .collect();
            let distribution: Map<_, _> = probabilities
                .iter()
                .enumerate()
                .map(|(index, value)| (index.to_string(), json!(value)))
                .collect();
            let score: f64 = probabilities
                .iter()
                .enumerate()
                .map(|(index, probability)| index as f64 * probability)
                .sum();
            let spread: f64 = probabilities
                .iter()
                .enumerate()
                .map(|(index, probability)| index.abs_diff(winner) as f64 * probability)
                .sum();
            let uniform = (0..n)
                .map(|index| (index as f64 - (n - 1) as f64 / 2.0).abs())
                .sum::<f64>()
                / n as f64;
            let confidence = if n == 1 {
                1.0
            } else {
                (1.0 - spread / uniform).max(0.0)
            };
            json!({"type":"score","score":score,"legend":legend,"probabilities":distribution,"confidence":confidence})
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests;
