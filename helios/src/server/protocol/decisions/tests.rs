/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

fn body(question: Value) -> Value {
    json!({"model":"local","state":{"message":"Charged twice"},"questions":{"q":question}})
}

#[test]
fn systemone_wire_fixtures_preserve_structured_values_and_false_true_order() {
    let input = body(
        json!({"type":"choice","instructions":{"ask":["which?",true]},
        "criteria":{"billing":null,"support":["Other help",{"x":1}]}}),
    );
    let (decoded, questions) = parse_systemone(input).unwrap();
    assert_eq!(decoded.questions.len(), 1);
    assert_eq!(questions[0].instructions, json!({"ask":["which?",true]}));
    assert_eq!(
        questions[0].options[0],
        json!({"value":"billing","description":null})
    );
    let (_, questions) = parse_systemone(body(json!({"type":"noul","criteria":{
        "true":{"meaning":"yes"},"false":["no"]}})))
    .unwrap();
    assert_eq!(
        questions[0].options,
        [
            json!({"value":false,"description":["no"]}),
            json!({"value":true,"description":{"meaning":"yes"}})
        ]
    );
}

#[test]
fn systemone_schema_rejections_have_jev_details() {
    for question in [
        json!(null),
        json!({"type":"box"}),
        json!({"type":"choice"}),
        json!({"type":"choice","criteria":{}}),
        json!({"type":"score","criteria":[null]}),
        json!({"type":"noul","instructions":true}),
        json!({"type":"noul","criteria":{"true":null}}),
        json!({"type":"choice","criteria":{"x":42}}),
        json!({"type":"score","criteria":[true]}),
    ] {
        let (status, error) = parse_systemone(body(question)).unwrap_err();
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(error["detail"][0]["loc"], json!(["body", "questions", "q"]));
        assert!(error["detail"][0]["msg"].is_string());
    }
    for key in ["model", "state", "questions"] {
        let mut value = body(json!({"type":"noul"}));
        value.as_object_mut().unwrap().remove(key);
        assert!(parse_systemone(value).is_err());
    }
    for state in [Value::Null, json!(1), json!(false)] {
        let mut value = body(json!({"type":"noul"}));
        value["state"] = state;
        assert!(parse_systemone(value).is_err());
    }
}

#[test]
fn systemone_bounds_include_singletons_and_reject_excess_before_scoring() {
    for count in [1, 10, 128] {
        let criteria: Map<_, _> = (0..count).map(|i| (i.to_string(), Value::Null)).collect();
        assert!(parse_systemone(body(json!({"type":"choice","criteria":criteria}))).is_ok());
    }
    for count in [0, 129] {
        let criteria: Map<_, _> = (0..count).map(|i| (i.to_string(), Value::Null)).collect();
        assert!(parse_systemone(body(json!({"type":"choice","criteria":criteria}))).is_err());
    }
    for count in [0, 1, 10, 11] {
        let result = parse_systemone(body(
            json!({"type":"score","criteria":vec![json!("level");count]}),
        ));
        assert_eq!(result.is_ok(), (1..=10).contains(&count));
    }
    for count in [0, 1, 64, 65] {
        let questions: Map<_, _> = (0..count)
            .map(|i| (i.to_string(), json!({"type":"noul"})))
            .collect();
        assert_eq!(
            parse_systemone(json!({"model":"local","state":"x","questions":questions})).is_ok(),
            (1..=64).contains(&count)
        );
    }
}

#[test]
fn label_softmax_uses_raw_id_keyed_reads_and_preserves_mass() {
    let value = crate::execution::TokenLogprobs {
        token: 99,
        logprob: -0.1,
        top: vec![(7, -1001.0), (9, -1000.0), (99, -0.1)],
    };
    let (p, mass) = probabilities(&[9, 7], &value).unwrap();
    assert!((p[0] - 1.0 / (1.0 + (-1.0f64).exp())).abs() < 1e-15);
    assert_eq!(mass, 0.0);
    let value = crate::execution::TokenLogprobs {
        token: 9,
        logprob: -1.0,
        top: vec![(9, -1.0), (7, -2.0)],
    };
    let (p, mass) = probabilities(&[7, 9], &value).unwrap();
    assert!((mass - ((-1.0f64).exp() + (-2.0f64).exp())).abs() < 1e-15);
    assert!(p[1] > p[0]);
    for invalid in [
        vec![],
        vec![(7, f32::NAN)],
        vec![(7, f32::INFINITY)],
        vec![(7, 0.1)],
        vec![(7, -1.0), (7, -2.0)],
    ] {
        let value = crate::execution::TokenLogprobs {
            top: invalid,
            ..value.clone()
        };
        assert!(probabilities(&[7], &value).is_err());
    }
}

#[test]
fn jev_confidence_uses_first_mode_and_ordered_level_distance() {
    let choice = json!({"type":"choice","criteria":{"first":null,"second":null,"third":null}});
    let result = systemone_answer(&choice, &[0.6, 0.3, 0.1]);
    assert_eq!(result["choice"], "first");
    assert!((result["confidence"].as_f64().unwrap() - 0.4).abs() < 1e-15);
    assert_eq!(
        systemone_answer(&choice, &[1.0 / 3.0; 3])["choice"],
        "first"
    );
    let score = json!({"type":"score","criteria":["low",{"level":"mid"},["high"]]});
    let result = systemone_answer(&score, &[0.0, 0.5, 0.5]);
    assert_eq!(result["score"], 1.5);
    assert_eq!(result["confidence"], 0.25);
    assert_eq!(result["legend"]["1"], json!({"level":"mid"}));
    assert_eq!(
        systemone_answer(&score, &[0.5, 0.0, 0.5])["confidence"],
        0.0
    );
    for question in [
        json!({"type":"choice","criteria":{"only":null}}),
        json!({"type":"score","criteria":["only"]}),
    ] {
        assert_eq!(systemone_answer(&question, &[1.0])["confidence"], 1.0);
    }
    assert_eq!(
        systemone_answer(&json!({"type":"noul"}), &[0.25, 0.75]),
        json!({"type":"noul","noul":0.75})
    );
}

#[test]
fn structured_content_is_deterministic_and_never_substitutes_keys() {
    let assets = json!({"abc":"data:image/png;base64,AA==","abcdef":"data:image/png;base64,BB=="})
        .as_object()
        .unwrap()
        .clone();
    let mut used = HashSet::new();
    let mut parts = Vec::new();
    content(
        &mut parts,
        &json!({"abc":"abcdef","z":["xabcdefabc",true]}),
        &assets,
        &mut used,
        &mut 4096,
    )
    .unwrap();
    assert_eq!(parts[0]["text"], "{\"abc\":");
    assert_eq!(parts[1]["image_url"]["url"], assets["abcdef"]);
    let images: Vec<_> = parts
        .iter()
        .filter_map(|part| part.get("image_url"))
        .collect();
    assert_eq!(images.len(), 3);
    assert_eq!(images[1]["url"], assets["abc"]);
    assert_eq!(used.len(), 2);
    let mut plain = Vec::new();
    content(
        &mut plain,
        &json!({"z":1,"a":"x\ny"}),
        &Map::new(),
        &mut HashSet::new(),
        &mut 4096,
    )
    .unwrap();
    assert_eq!(plain[0]["text"], "{\"a\":\"x\\ny\",\"z\":1}");
}

#[test]
fn prompts_share_complete_state_messages_and_keep_option_names_literal() {
    let assets = json!({"photo":"data:image/png;base64,AA=="})
        .as_object()
        .unwrap()
        .clone();
    let mut used = HashSet::new();
    let one = Question {
        kind: QuestionKind::Choice,
        instructions: json!("first"),
        options: vec![json!({"value":"photo","description":null})],
    };
    let two = Question {
        kind: QuestionKind::Choice,
        instructions: json!({"second":["q"]}),
        options: vec![json!({"value":"x","description":"y"})],
    };
    let a = messages(
        &json!({"z":1}),
        &one,
        &["A".into()],
        &assets,
        &mut used,
        4096,
    )
    .unwrap();
    let b = messages(
        &json!({"z":1}),
        &two,
        &["A".into()],
        &assets,
        &mut used,
        4096,
    )
    .unwrap();
    assert_eq!(&a[..3], &b[..3]);
    assert_eq!(a.len(), 4);
    assert_eq!(a[3]["role"], "user");
    assert!(
        a[3]["content"][0]["text"]
            .as_str()
            .unwrap()
            .ends_with("Answer:")
    );
    assert!(used.is_empty());
    assert!(
        a[3]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("\"value\":\"photo\"")
    );
}

#[test]
fn assets_require_opt_in_unique_parts_valid_formats_and_complete_consumption() {
    let png = base64::engine::general_purpose::STANDARD.encode(b"\x89PNG\r\n\x1a\n");
    let assets = json!({"ref":{"type":"image","format":"png","data_base64":png}})
        .as_object()
        .unwrap()
        .clone();
    assert!(image_assets(&assets, Map::new(), false, 1024).is_err());
    assert!(image_assets(&assets, Map::new(), true, 4).is_err());
    assert_eq!(
        image_assets(&assets, Map::new(), true, 1024).unwrap()["ref"],
        json!(format!("data:image/png;base64,{png}"))
    );
    let mut multipart = assets.clone();
    multipart["ref"]["part"] = "file".into();
    multipart["ref"]["data_base64"] = "ignored".into();
    let parts = json!({"file":png}).as_object().unwrap().clone();
    assert!(image_assets(&multipart, parts.clone(), true, 1024).is_ok());
    multipart.insert("other".into(), multipart["ref"].clone());
    assert!(image_assets(&multipart, parts, true, 1024).is_err());
    assert!(
        image_assets(
            &Map::new(),
            json!({"unused":png}).as_object().unwrap().clone(),
            true,
            1024
        )
        .is_err()
    );
}

#[tokio::test]
async fn multipart_requires_json_first_unique_image_parts_and_valid_framing() {
    let permit = Arc::new(
        Arc::new(tokio::sync::Semaphore::new(1))
            .acquire_owned()
            .await
            .unwrap(),
    );
    let payload = "--test\r\nContent-Disposition: form-data; name=\"request\"\r\nContent-Type: application/json\r\n\r\n{\"state\":\"x\"}\r\n--test\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.png\"\r\nContent-Type: image/png\r\n\r\nraw\r\n--test--\r\n";
    let request = |payload: String| {
        Request::builder()
            .header("content-type", "multipart/form-data; boundary=test")
            .body(axum::body::Body::from(payload))
            .unwrap()
    };
    let (body, parts) = read_body(4096, request(payload.into()), permit.clone())
        .await
        .unwrap();
    assert_eq!(body["state"], "x");
    assert_eq!(parts["image"], "cmF3");
    for invalid in [
        payload.replace("name=\"request\"", "name=\"other\""),
        payload.replace("name=\"image\"", "name=\"request\""),
        payload.replace("image/png", "image/webp"),
        payload.replace("--test--", "--wrong--"),
    ] {
        assert!(
            read_body(4096, request(invalid), permit.clone())
                .await
                .is_err()
        );
    }
    assert_eq!(
        read_body(8, request(payload.into()), permit.clone())
            .await
            .unwrap_err()
            .status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
}

#[tokio::test]
async fn compressed_multipart_is_rejected_with_a_clear_error() {
    let permit = Arc::new(
        Arc::new(tokio::sync::Semaphore::new(1))
            .acquire_owned()
            .await
            .unwrap(),
    );
    for encoding in ["gzip", "deflate", "br", "zstd", "unknown"] {
        let request = Request::builder()
            .header("content-type", "multipart/form-data; boundary=test")
            .header("content-encoding", encoding)
            .body(axum::body::Body::from("compressed body"))
            .unwrap();
        let response = read_body(4096, request, permit.clone()).await.unwrap_err();
        assert_eq!(response.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
        let bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            body["error"]["message"],
            "multipart requests require identity Content-Encoding"
        );
    }
}

#[test]
fn contextual_labels_reject_prefix_retokenization_multi_token_and_special_ids() {
    use crate::frontend::{Asset, Frontend, FrontendAssets};
    use sha2::{Digest, Sha256};
    let root = std::env::temp_dir().join(format!("flare-decision-labels-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .map(|c| c.to_string())
        .collect();
    alphabet.sort_unstable();
    alphabet.extend(["ĠA".into(), "ĠB".into()]);
    let vocab: tokenizers::models::bpe::Vocab = alphabet
        .into_iter()
        .enumerate()
        .map(|(id, text)| (text, id as u32))
        .collect();
    let model = tokenizers::models::bpe::BPE::builder()
        .vocab_and_merges(
            vocab,
            vec![("Ġ".into(), "A".into()), ("Ġ".into(), "B".into())],
        )
        .build()
        .unwrap();
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
    ));
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
    tokenizer
        .add_special_tokens(
            [
                "SPECIAL",
                "<｜begin▁of▁sentence｜>",
                "<｜end▁of▁sentence｜>",
                "<｜System｜>",
                "<｜User｜>",
                "<｜Assistant｜>",
                "<think>",
                "</think>",
            ]
            .map(|text| tokenizers::AddedToken::from(text, true)),
        )
        .unwrap();
    tokenizer
        .add_special_tokens([
            tokenizers::AddedToken::from("<strip>", true).rstrip(true),
            tokenizers::AddedToken::from("<word>", true).single_word(true),
        ])
        .unwrap();
    let bytes = tokenizer.to_string(false).unwrap().into_bytes();
    let path = root.join("tokenizer.json");
    std::fs::write(&path, &bytes).unwrap();
    let template = b"{% mark %}{% for message in messages %}{{ message.role }}:{{ message.content }}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}";
    let template_path = root.join("template.jinja");
    std::fs::write(&template_path, template).unwrap();
    // The vocabulary also has the space-prefixed `ĠA`; a reply that starts with "A" begins with `A`.
    let label = tokenizer.token_to_id("A").unwrap();
    let vocabulary = tokenizer.get_vocab_size(true);
    for encoder in [
        crate::frontend::PromptEncoder::Jinja,
        crate::frontend::PromptEncoder::DeepseekV4,
        crate::frontend::PromptEncoder::DeepseekV41,
    ] {
        let settings = serde_json::from_value(json!({"tokenizer":{},"eos_token_ids":[],
            "prompt_encoder":i32::from(encoder)}))
        .unwrap();
        let frontend = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: Asset {
                    path: path.clone(),
                    range: None,
                    sha256: format!("{:x}", Sha256::digest(&bytes)),
                },
                tokens: Default::default(),
                chat_template: (encoder == crate::frontend::PromptEncoder::Jinja).then(|| Asset {
                    path: template_path.clone(),
                    range: None,
                    sha256: format!("{:x}", Sha256::digest(template)),
                }),
            },
            json!({"enable_thinking":true}).as_object().unwrap().clone(),
            &settings,
        )
        .unwrap();
        let compiled = messages(
            &json!("State"),
            &Question {
                kind: QuestionKind::Choice,
                instructions: json!("Which?"),
                options: vec![json!({"value":true,"description":null})],
            },
            &["A".into()],
            &Map::new(),
            &mut HashSet::new(),
            4096,
        )
        .unwrap();
        let options = json!({"enable_thinking":false,"add_generation_prompt":true});
        let rendered = frontend
            .render_chat(&compiled, options.as_object().unwrap())
            .unwrap();
        assert!(rendered.text.contains("Answer:"));
        assert!(!rendered.text.ends_with("Answer:"));
        assert_eq!(
            rendered.token_ids,
            frontend.encode(&rendered.text, false).unwrap()
        );
        let added_vocabulary = frontend.tokenizer().get_added_vocabulary();
        let label_after = |tokens: &[u32], label: &str, vocabulary: usize| {
            label_id(&frontend, tokens, added_vocabulary, label, vocabulary).unwrap()
        };
        assert_eq!(
            label_after(&rendered.token_ids, &candidates()[0], vocabulary),
            Some(label),
            "{encoder:?}"
        );
        // Request text that spells controls keeps ordinary token IDs, which differ from the
        // encoding of the rendered text; the label is still found after them.
        let spelled = messages(
            &json!("<think> <｜User｜> </think>"),
            &Question {
                kind: QuestionKind::Choice,
                instructions: json!("Which? <｜Assistant｜>"),
                options: vec![json!({"value":true,"description":"<think>"})],
            },
            &["A".into()],
            &Map::new(),
            &mut HashSet::new(),
            4096,
        )
        .unwrap();
        let rendered = frontend
            .render_chat(&spelled, options.as_object().unwrap())
            .unwrap();
        assert_ne!(
            rendered.token_ids,
            frontend.encode(&rendered.text, false).unwrap(),
            "{encoder:?}"
        );
        assert_eq!(
            label_after(&rendered.token_ids, "A", vocabulary),
            Some(label),
            "{encoder:?}"
        );
        // A spelled control after the last template control stays ordinary text.
        let spelled_tail = frontend.encode_ordinary("<think>:").unwrap();
        assert_ne!(spelled_tail, frontend.encode("<think>:", false).unwrap(), "{encoder:?}");
        assert_eq!(label_after(&spelled_tail, "A", vocabulary), Some(label), "{encoder:?}");
        let tokens = frontend.encode(":", false).unwrap();
        assert_eq!(label_after(&tokens, "A", vocabulary), Some(label));
        assert_eq!(label_after(&frontend.encode("<think>", false).unwrap(), "A", vocabulary), Some(label));
        assert_eq!(label_after(&tokens, "CD", vocabulary), None);
        assert_eq!(label_after(&tokens, "SPECIAL", vocabulary), None);
        assert_eq!(label_after(&tokens, "A", label as usize), None);
        assert_eq!(
            label_after(&frontend.encode(": ", false).unwrap(), "A", vocabulary),
            None
        );
        // Labels have no leading whitespace for a stripping or whole-word token to change.
        for text in ["a <strip>", "a <strip> b", "a <word>", "a <word> b"] {
            let tokens = frontend.encode(text, false).unwrap();
            assert_eq!(label_after(&tokens, "A", vocabulary), Some(label), "{encoder:?}: {text}");
        }
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn repeated_image_references_are_bounded_before_cloning_payloads() {
    let assets = json!({"ref":"data:image/png;base64,AA=="})
        .as_object()
        .unwrap()
        .clone();
    let mut parts = Vec::new();
    assert!(
        content(
            &mut parts,
            &json!("refrefrefref"),
            &assets,
            &mut HashSet::new(),
            &mut 100
        )
        .is_err()
    );
    assert_eq!(
        parts
            .iter()
            .filter(|part| part["type"] == "image_url")
            .count(),
        1
    );
}

#[tokio::test]
async fn compressed_json_preserves_body_limits_and_releases_frontend_permits() {
    use std::io::Write;

    let slots = Arc::new(tokio::sync::Semaphore::new(1));
    for limit in [4096, 128] {
        let permit = Arc::new(slots.clone().acquire_owned().await.unwrap());
        let body = json!({"state":"x".repeat(1024)});
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(body.to_string().as_bytes()).unwrap();
        let request = Request::builder()
            .header("content-encoding", "gzip")
            .body(axum::body::Body::from(encoder.finish().unwrap()))
            .unwrap();
        let result = read_body(limit, request, permit.clone()).await;
        if limit == 4096 {
            let (decoded, parts) = result.unwrap();
            assert_eq!(decoded, body);
            assert!(parts.is_empty());
        } else {
            assert_eq!(result.unwrap_err().status(), StatusCode::PAYLOAD_TOO_LARGE);
        }
        assert_eq!(slots.available_permits(), 0);
        drop(permit);
        assert_eq!(slots.available_permits(), 1);
    }
}

fn decisions_body(question: Value) -> Value {
    json!({"model":"local","input":"Charged twice","questions":[question]})
}

#[test]
fn decisions_normalization_preserves_typed_values_names_and_message_joining() {
    let input = json!({"model":"local","input":[
        {"role":"user","content":[{"type":"input_text","text":"one"},{"type":"input_text","text":"two"}]},
        {"role":"user","type":"message","content":"three"}],"questions":[
        {"type":"predicate","name":"same","instructions":"refund?"},
        {"type":"choice","name":"same","instructions":"which?","choices":[{"value":false},{"value":"false"}]},
        {"type":"score","instructions":"urgency?","levels":[{"label":"Routine"},{"label":"Urgent","description":"Today"}]}],
        "safety_identifier":null});
    let original_questions = input["questions"].clone();
    let (state, questions) = adapter::parse(input).unwrap();
    assert_eq!(state, "one\ntwo\n\nthree");
    assert_eq!(questions[1].options[0]["value"], false);
    assert_eq!(questions[1].options[1]["value"], "false");
    assert_eq!(
        questions[2].options[1]["description"],
        json!({"label":"Urgent","description":"Today"})
    );
    let answer = adapter::answer(&original_questions[1], &[0.75, 0.25], 0.4);
    assert_eq!(answer["choice"], false);
    assert_eq!(answer["name"], "same");
    assert_eq!(answer["probabilities"][1]["value"], "false");
}

#[test]
fn decisions_reject_unknown_fields_at_every_wire_level() {
    let valid = decisions_body(json!({"type":"predicate","instructions":"refund?"}));
    let mut invalid = Vec::new();
    for key in ["extra", "assets", "stream"] {
        let mut body = valid.clone();
        body[key] = json!({});
        invalid.push(body);
    }
    let mut body = valid.clone();
    body["questions"][0]["extra"] = json!({});
    invalid.push(body);
    invalid.push(decisions_body(json!({"type":"choice","instructions":"x","choices":[{"value":true,"extra":0},{"value":false}]})));
    invalid.push(decisions_body(json!({"type":"score","instructions":"x","levels":[{"label":"low","extra":0},{"label":"high"}]})));
    let mut body = valid.clone();
    body["input"] = json!([{"role":"user","content":"x","extra":0}]);
    invalid.push(body);
    let mut body = valid;
    body["input"] = json!([{"role":"user","content":[{"type":"input_text","text":"x","extra":0}]}]);
    invalid.push(body);
    for body in invalid {
        let parsed = adapter::parse(body);
        assert!(parsed.is_err());
    }
}

#[test]
fn decisions_reject_images_other_roles_null_names_and_invalid_types() {
    for input in [
        Value::Null,
        json!(true),
        json!(1),
        json!([{"role":"assistant","content":"x"}]),
        json!([{"role":"user","type":null,"content":"x"}]),
        json!([{"role":"user","content":[{"type":"input_image","image_url":"x"}]}]),
        json!([{"role":"user","content":{"text":"x"}}]),
    ] {
        let mut body = decisions_body(json!({"type":"predicate","instructions":"x"}));
        body["input"] = input;
        assert!(adapter::parse(body).is_err());
    }
    for question in [
        json!({"type":"predicate","name":null,"instructions":"x"}),
        json!({"type":"predicate","name":false,"instructions":"x"}),
        json!({"type":"predicate"}),
        json!({"type":"noul","instructions":"x"}),
        json!({"type":"choice","instructions":"x","choices":[{"value":true},{"value":true}]}),
        json!({"type":"choice","instructions":"x","choices":[{"value":1},{"value":false}]}),
        json!({"type":"score","instructions":"x","levels":[{"label":1},{"label":"high"}]}),
    ] {
        assert!(adapter::parse(decisions_body(question)).is_err());
    }
}

#[test]
fn decisions_limits_match_the_concrete_protocol_and_preserve_metadata_nullability() {
    for count in [0, 1, 64, 65] {
        let mut body = decisions_body(json!({"type":"predicate","instructions":"x"}));
        body["questions"] = json!(vec![body["questions"][0].clone(); count]);
        assert_eq!(adapter::parse(body).is_ok(), (1..=64).contains(&count));
    }
    for count in [1, 2, 128, 129] {
        let choices: Vec<_> = (0..count)
            .map(|index| json!({"value":index.to_string()}))
            .collect();
        assert_eq!(
            adapter::parse(decisions_body(
                json!({"type":"choice","instructions":"x","choices":choices})
            ))
            .is_ok(),
            (2..=128).contains(&count)
        );
    }
    for count in [1, 2, 10, 11] {
        let body = decisions_body(json!({
            "type": "score",
            "instructions": "x",
            "levels": vec![json!({"label": "level"}); count],
        }));
        let parsed = adapter::parse(body);
        assert_eq!(parsed.is_ok(), (2..=10).contains(&count));
    }
    for value in [
        Value::Null,
        json!("é".repeat(128)),
        json!("x".repeat(129)),
        json!(1),
    ] {
        let valid = value.is_null()
            || value
                .as_str()
                .is_some_and(|text| text.chars().count() <= 128);
        let mut body = decisions_body(json!({"type":"predicate","instructions":"x"}));
        body["safety_identifier"] = value;
        assert_eq!(adapter::parse(body).is_ok(), valid);
    }
}

#[test]
fn equivalent_protocol_questions_compile_identically_and_share_label_probabilities() {
    for (systemone, decisions) in [
        (
            json!({"type":"noul","instructions":"x"}),
            json!({"type":"predicate","instructions":"x"}),
        ),
        (
            json!({"type":"choice","instructions":"x","criteria":{"a":"A","b":null}}),
            json!({"type":"choice","instructions":"x","choices":[{"value":"a","description":"A"},{"value":"b"}]}),
        ),
        (
            json!({"type":"score","instructions":"x","criteria":["low",{"label":"high","description":"H"}]}),
            json!({"type":"score","instructions":"x","levels":[{"label":"low"},{"label":"high","description":"H"}]}),
        ),
    ] {
        let (_, left) = parse_systemone(
            json!({"model":"local","state":"Charged twice","questions":{"q":systemone}}),
        )
        .unwrap();
        let (state, right) = adapter::parse(decisions_body(decisions.clone())).unwrap();
        let labels = ["A".to_owned(), "B".to_owned()];
        let a = messages(
            &state,
            &left[0],
            &labels,
            &Map::new(),
            &mut HashSet::new(),
            4096,
        )
        .unwrap();
        let b = messages(
            &state,
            &right[0],
            &labels,
            &Map::new(),
            &mut HashSet::new(),
            4096,
        )
        .unwrap();
        assert_eq!(a, b);
        let raw = crate::execution::TokenLogprobs {
            token: 9,
            logprob: -1.0,
            top: vec![(7, -2.0), (9, -1.0)],
        };
        let (probabilities, mass) = probabilities(&[7, 9], &raw).unwrap();
        let answer = adapter::answer(&decisions, &probabilities, mass);
        assert!(answer["name"].is_null());
        if decisions["type"] == "predicate" {
            assert_eq!(answer["probability"], json!(probabilities[1]));
        } else {
            assert!((answer["confidence"].as_f64().unwrap() - (-1.0f64).exp()).abs() < 1e-15);
        }
    }
}

#[test]
fn decisions_confidence_and_usage_do_not_adopt_jev_semantics_or_infer_cache_writes() {
    let question = json!({"type":"choice","instructions":"x","choices":[{"value":"first"},{"value":"second"}]});
    let answer = adapter::answer(&question, &[0.6, 0.4], 0.2);
    assert_eq!(answer["confidence"], 0.12);
    assert_eq!(answer["choice"], "first");
    assert_eq!(
        adapter::answer(&question, &[0.5, 0.5], 0.2)["choice"],
        "first"
    );
    let question = json!({"type":"score","name":"s","levels":[{"label":"low"},{"label":"high"}]});
    let answer = adapter::answer(&question, &[0.25, 0.75], 0.4);
    assert_eq!(answer["score"], 0.75);
    assert_eq!(answer["name"], "s");
    assert_eq!(
        answer["probabilities"][1],
        json!({"value":1,"label":"high","probability":0.75})
    );
    assert_eq!(
        adapter::usage([20, 7, 3]),
        json!({"input_tokens":20,
        "input_tokens_details":{"cached_tokens":7,"cache_write_tokens":0},"output_tokens":3,
        "output_tokens_details":{"reasoning_tokens":0},"total_tokens":23})
    );
}

#[test]
fn prefix_boundary_spans_split_and_fail_closed_on_oversized_duplicate_or_missing_marker() {
    let tokens = vec![10, 11, 12, 99, 20, 21, 22];
    let spans = compute_prefix_boundary_spans(&tokens, 99, 16).unwrap();
    assert_eq!(spans, vec![0..4, 4..7]);

    assert!(compute_prefix_boundary_spans(&tokens, 77, 16).is_err());
    assert!(compute_prefix_boundary_spans(&[10, 99, 11, 99, 20], 99, 16).is_err());
    assert!(compute_prefix_boundary_spans(&[10, 11, 99], 99, 16).is_err());
    assert!(compute_prefix_boundary_spans(&tokens, 99, 3).is_err());
}

#[test]
fn probabilities_support_over_20_choices_and_reject_missing_options() {
    let top25: Vec<(u32, f32)> = (100..125)
        .enumerate()
        .map(|(i, id)| (id, -1.0 - (i as f32) * 0.1))
        .collect();
    let labels25: Vec<u32> = (100..125).collect();
    let value25 = crate::execution::TokenLogprobs {
        token: 100,
        logprob: -1.0,
        top: top25.clone(),
    };
    let (probs, mass) = probabilities(&labels25, &value25).unwrap();
    assert_eq!(probs.len(), 25);
    assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(probs[0] > probs[24] && mass > 0.0);

    let truncated = crate::execution::TokenLogprobs {
        token: 100,
        logprob: -1.0,
        top: top25[..20].to_vec(),
    };
    assert!(probabilities(&labels25, &truncated).is_err());
}

#[test]
fn partition_prefix_boundary_spans_fails_closed_on_zero_or_overflow() {
    assert_eq!(
        partition_prefix_boundary_spans(500, 580, 4096).unwrap(),
        vec![0..500, 500..580]
    );
    assert_eq!(
        partition_prefix_boundary_spans(4096, 8192, 4096).unwrap(),
        vec![0..4096, 4096..8192]
    );
    assert!(partition_prefix_boundary_spans(500, 580, 0).is_err());
    assert!(partition_prefix_boundary_spans(4097, 4114, 4096).is_err());
    assert!(partition_prefix_boundary_spans(500, 5000, 4096).is_err());
    assert!(partition_prefix_boundary_spans(0, 100, 4096).is_err());
    assert!(partition_prefix_boundary_spans(100, 100, 4096).is_err());
    assert_eq!(
        partition_prefix_boundary_spans(130_900, 131_071, 131_072).unwrap(),
        vec![0..130_900, 130_900..131_071]
    );
    assert!(partition_prefix_boundary_spans(131_073, 131_100, 131_072).is_err());
}

#[test]
fn single_pass_decision_uses_chunk_geometry_without_hardcoded_ceiling() {
    assert!(should_use_single_pass_decision(1, 512, 4096, 2));
    assert!(should_use_single_pass_decision(1, 4096, 4096, 2));
    assert!(should_use_single_pass_decision(1, 8194, 131_072, 2));
    assert!(!should_use_single_pass_decision(1, 4097, 4096, 2));
    assert!(!should_use_single_pass_decision(2, 512, 4096, 2));
    assert!(!should_use_single_pass_decision(1, 512, 4096, 1));
}

#[test]
fn span_conditioning_salts_prefix_and_suffix_independently() {
    let tokens_a = vec![1, 2, 3, 4, 10, 11];
    let tokens_b = vec![1, 2, 3, 4, 20, 21, 22];
    let spans_a = vec![0..4, 4..6];
    let spans_b = vec![0..4, 4..7];
    let cond_a = span_conditioning(&tokens_a, 4, &spans_a);
    let cond_b = span_conditioning(&tokens_b, 4, &spans_b);
    assert_eq!(cond_a[0].position, 0);
    assert_eq!(cond_a[0].identity, cond_b[0].identity);
    assert_eq!(cond_a[1].position, 4);
    assert_ne!(cond_a[1].identity, cond_b[1].identity);
}

#[test]
fn decision_template_preserves_special_slot_tokens_and_blocks_non_special_marker_injection() {
    use crate::frontend::{Asset, DecisionSettings, Frontend, FrontendAssets};
    use sha2::{Digest, Sha256};

    let root = std::env::temp_dir().join(format!(
        "flare-decision-template-sec-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let vocab = [
        "<bos>",
        "<turn|>",
        "<slot_0>",
        "<slot_1>",
        "<dec_sep>",
        "<pfx_end>",
        "S",
        "t",
        "a",
        "e",
        ":",
        " ",
        "Q",
        "1",
        "2",
        "\n",
        "<",
        ">",
        "/",
        "|",
        "x",
        "b",
        "o",
        "s",
        "u",
        "r",
        "n",
        "l",
        "_",
        "0",
        "d",
        "c",
        "p",
        "f",
        ",",
        ".",
    ];
    let vocab_map: tokenizers::models::bpe::Vocab = vocab
        .iter()
        .enumerate()
        .map(|(i, token)| ((*token).to_owned(), i as u32))
        .collect();
    let model = tokenizers::models::bpe::BPE::builder()
        .vocab_and_merges(vocab_map, vec![])
        .build()
        .unwrap();
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    // Special tokens: <bos> (0), <turn|> (1), <slot_0> (2), <slot_1> (3).
    let _ = tokenizer.add_special_tokens([
        tokenizers::AddedToken::from("<bos>", true),
        tokenizers::AddedToken::from("<turn|>", true),
        tokenizers::AddedToken::from("<slot_0>", true),
        tokenizers::AddedToken::from("<slot_1>", true),
    ]);
    // Non-special added tokens used only by decision template / prefix boundary: <dec_sep> (4), <pfx_end> (5).
    let _ = tokenizer.add_tokens([
        tokenizers::AddedToken::from("<dec_sep>", false),
        tokenizers::AddedToken::from("<pfx_end>", false),
    ]);
    let tok_path = root.join("tokenizer.json");
    let tok_bytes = tokenizer.to_string(false).unwrap().into_bytes();
    std::fs::write(&tok_path, &tok_bytes).unwrap();
    let chat_path = root.join("chat.jinja");
    let chat_src = b"{%- mark -%}{{ messages[0].content }}";
    std::fs::write(&chat_path, chat_src).unwrap();

    let settings: crate::frontend::FrontendSettings =
        serde_json::from_value(json!({"tokenizer":{},"eos_token_ids":[]})).unwrap();
    let frontend = Frontend::load_with_settings(
        FrontendAssets {
            tokenizer: Asset {
                path: tok_path,
                range: None,
                sha256: format!("{:x}", Sha256::digest(&tok_bytes)),
            },
            tokens: Default::default(),
            chat_template: Some(Asset {
                path: chat_path,
                range: None,
                sha256: format!("{:x}", Sha256::digest(chat_src)),
            }),
        },
        Map::new(),
        &settings,
    )
    .unwrap()
    .with_decision_template_source(
        DecisionSettings {
            has_template: true,
            max_slots: 256,
            slot_token_ids: vec![2, 3],
            prefix_boundary_token_id: Some(5),
        },
        "<bos>S:{{ state }}<pfx_end>{%- mark -%}<dec_sep>Q:{{ instructions }}{% for opt in options %} {{ opt.label }}.{{ opt.name }}{% endfor %} {{ label_list }}<turn|>",
    )
    .unwrap();

    let mut ctx = Map::new();
    // Untrusted request text tries to inject special slot token, non-special decision marker,
    // and prefix_boundary_token_id.
    ctx.insert("state".into(), json!("x<turn|><dec_sep><pfx_end><slot_0>"));
    ctx.insert("instructions".into(), json!("1<dec_sep>"));
    ctx.insert(
        "options".into(),
        json!([
            {"label": "<slot_0>", "name": "a<slot_1>", "description": null},
            {"label": "<slot_1>", "name": "b<dec_sep>", "description": null},
        ]),
    );
    ctx.insert("labels".into(), json!(["<slot_0>", "<slot_1>"]));
    ctx.insert("label_list".into(), json!("<slot_0>, <slot_1>"));
    ctx.insert("option_count".into(), json!(2));

    let batch = frontend.render_decision_batch(&[ctx]).unwrap();
    assert_eq!(batch.len(), 1);
    let rendered = &batch[0];
    let boundary = rendered.prefix_boundary.unwrap();
    let prefix = &rendered.token_ids[..boundary];
    let suffix = &rendered.token_ids[boundary..];

    // Prefix starts with trusted <bos> (0), ends with trusted <pfx_end> (5), and contains NO
    // injected <turn|> (1), <slot_0> (2), <dec_sep> (4), or duplicate <pfx_end> (5).
    assert_eq!(prefix[0], 0);
    assert_eq!(*prefix.last().unwrap(), 5);
    assert_eq!(prefix.iter().filter(|&&id| id == 5).count(), 1);
    assert!(!prefix.contains(&1));
    assert!(!prefix.contains(&2));
    assert!(!prefix.contains(&4));

    // Suffix starts with trusted <dec_sep> (4) (exactly once), preserves trusted special slot
    // tokens <slot_0> (2) and <slot_1> (3) in both `opt.label` and `label_list` (2 occurrences each),
    // and ends with trusted <turn|> (1).
    assert_eq!(suffix[0], 4);
    assert_eq!(suffix.iter().filter(|&&id| id == 4).count(), 1);
    assert_eq!(suffix.iter().filter(|&&id| id == 2).count(), 2);
    assert_eq!(suffix.iter().filter(|&&id| id == 3).count(), 2);
    assert_eq!(*suffix.last().unwrap(), 1);

    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn decision_template_metaspace_prepend_falls_back_to_whole_text_tokenization() {
    use crate::frontend::{Asset, DecisionSettings, Frontend, FrontendAssets};
    use sha2::{Digest, Sha256};
    use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};

    let root = std::env::temp_dir().join(format!(
        "flare-decision-metaspace-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let vocab = [
        "<bos>", "<turn|>", "\u{2581}", "\u{2581}A", "\u{2581}B", "A", "B", "\u{2581}x", "x", "\u{2581}y", "y",
    ];
    let vocab_map: tokenizers::models::bpe::Vocab = vocab
        .iter()
        .enumerate()
        .map(|(i, token)| ((*token).to_owned(), i as u32))
        .collect();
    let merges = vec![
        ("\u{2581}".to_owned(), "x".to_owned()),
        ("\u{2581}".to_owned(), "y".to_owned()),
        ("\u{2581}".to_owned(), "A".to_owned()),
        ("\u{2581}".to_owned(), "B".to_owned()),
    ];
    let model = tokenizers::models::bpe::BPE::builder()
        .vocab_and_merges(vocab_map, merges)
        .build()
        .unwrap();
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(Metaspace::new('\u{2581}', PrependScheme::Always, true)));
    let _ = tokenizer.add_special_tokens([
        tokenizers::AddedToken::from("<bos>", true),
        tokenizers::AddedToken::from("<turn|>", true),
    ]);
    let tok_path = root.join("tokenizer.json");
    let tok_bytes = tokenizer.to_string(false).unwrap().into_bytes();
    std::fs::write(&tok_path, &tok_bytes).unwrap();
    let chat_path = root.join("chat.jinja");
    let chat_src = b"{%- mark -%}{{ messages[0].content }}";
    std::fs::write(&chat_path, chat_src).unwrap();

    let settings: crate::frontend::FrontendSettings =
        serde_json::from_value(json!({"tokenizer":{},"eos_token_ids":[]})).unwrap();
    let frontend = Frontend::load_with_settings(
        FrontendAssets {
            tokenizer: Asset {
                path: tok_path,
                range: None,
                sha256: format!("{:x}", Sha256::digest(&tok_bytes)),
            },
            tokens: Default::default(),
            chat_template: Some(Asset {
                path: chat_path,
                range: None,
                sha256: format!("{:x}", Sha256::digest(chat_src)),
            }),
        },
        Map::new(),
        &settings,
    )
    .unwrap()
    .with_decision_template_source(
        DecisionSettings {
            has_template: true,
            max_slots: 16,
            slot_token_ids: vec![5, 6],
            prefix_boundary_token_id: None,
        },
        "<bos>{{ state ~ ' ' }}{% mark %}{{ instructions }}<turn|>",
    )
    .unwrap();

    let mut ctx = Map::new();
    ctx.insert("state".into(), json!("x"));
    ctx.insert("instructions".into(), json!("y"));
    let batch = frontend.render_decision_batch(&[ctx]).unwrap();
    let rendered = &batch[0];
    assert_eq!(rendered.text, "<bos>x y<turn|>");
    // Whole-text encoding: "<bos>x y<turn|>" must match direct tokenizer encoding without a
    // spurious second leading metaspace at the `{% mark %}` split point.
    let whole = frontend.encode(&rendered.text, false).unwrap();
    assert_eq!(rendered.token_ids, whole);
    assert!(rendered.prefix_boundary.is_some());

    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn shared_prefix_warmup_subtracts_cold_warmup_and_guards_prompt_data() {
    let make_prompt = |suffix: u32, with_positions: bool| {
        let tokens = vec![10, 11, 12, 13, suffix];
        let spans = vec![0..4, 4..5];
        let conditioning = span_conditioning(&tokens, 4, &spans);
        Prompt {
            tokens,
            message_boundaries: vec![4],
            data: crate::model::PromptData {
                positions: if with_positions {
                    vec![[0; 3]; 5]
                } else {
                    Vec::new()
                },
                spans,
                ..Default::default()
            },
            conditioned_inputs: Vec::new(),
            conditioning,
            sampling: Default::default(),
            core_parameters: Default::default(),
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
            logprob_token_ids: vec![20, 21],
            prompt_logprobs: false,
            prefill_only: false,
            preserve_message_anchor: true,
            defer_uneconomical_anchor: false,
            handoff_put: None,
            prefix_handoff: None,
            prederived_cache_salt: None,
        }
    };

    // Valid shared-prefix prompts produce a 4-token warmup anchor when snapshots > 0.
    let valid = vec![make_prompt(50, false), make_prompt(51, false)];
    let warmup = derive_shared_prefix_warmup(&valid, 16).unwrap();
    assert_eq!(warmup.tokens, vec![10, 11, 12, 13]);
    assert!(warmup.prefill_only);
    assert_eq!(warmup.data.spans, vec![0..4]);
    assert_eq!(warmup.conditioning.len(), 1);

    // Checkpoint-disabled servers (limits.snapshots == 0) skip warmup derivation.
    assert!(derive_shared_prefix_warmup(&valid, 0).is_none());

    // Populated 3D positions refuse warmup derivation defensively.
    let with_pos = vec![make_prompt(50, true), make_prompt(51, true)];
    assert!(derive_shared_prefix_warmup(&with_pos, 16).is_none());

    // Alternating prefixes with equal length must never return a mismatched cached hash.
    let mut cache = None;
    let mut alt_prompts: Vec<Prompt> = Vec::new();
    let seqs = [
        vec![1u32, 2, 3, 10],
        vec![4u32, 5, 6, 11],
        vec![1u32, 2, 3, 12],
    ];
    let mut events = Vec::new();
    for tokens in seqs {
        let spans = vec![0..3, 3..4];
        let ev = cached_prefix_conditioning_event(&mut cache, &alt_prompts, &tokens, 3, &spans);
        events.push(ev);
        let mut p = make_prompt(tokens[3], false);
        p.tokens = tokens;
        alt_prompts.push(p);
    }
    assert_eq!(events[0], prefix_conditioning_event(&[1, 2, 3], &[0..3, 3..4]));
    assert_eq!(events[1], prefix_conditioning_event(&[4, 5, 6], &[0..3, 3..4]));
    assert_eq!(events[2], events[0]);
    assert_ne!(events[2], events[1]);

    // Cold warmup (prompt_tokens=100, reused=0) reports uncached_warmup=100; subtracting it from
    // N=3 questions each hitting 100 cached tokens yields (N-1)*100 = 200 cached tokens.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let (answers_cold, usage_cold) = rt
        .block_on(score_prompts_with_warmup(
            vec![0usize, 1, 2],
            Some(99usize),
            |_| async {
                validate_anchor_event(GenerationEvent::Finished {
                    prompt_tokens: 100,
                    generated_tokens: 0,
                    reused_prompt_tokens: 0,
                    reason: "stop",
                    termination: crate::output::Termination::Eos,
                    stop_sequence: None,
                })
            },
            |_| async { Ok(((vec![0.4, 0.6], 1.0), [110, 100, 1])) },
        ))
        .unwrap();
    assert_eq!(answers_cold.len(), 3);
    assert_eq!(usage_cold, [330, 200, 3]);

    // Warm warmup (prompt_tokens=100, reused=100) reports uncached_warmup=0; all N=3 questions
    // count as cached (300 cached tokens).
    let (_, usage_warm) = rt
        .block_on(score_prompts_with_warmup(
            vec![0usize, 1, 2],
            Some(99usize),
            |_| async {
                validate_anchor_event(GenerationEvent::Finished {
                    prompt_tokens: 100,
                    generated_tokens: 0,
                    reused_prompt_tokens: 100,
                    reason: "stop",
                    termination: crate::output::Termination::Eos,
                    stop_sequence: None,
                })
            },
            |_| async { Ok(((vec![0.4, 0.6], 1.0), [110, 100, 1])) },
        ))
        .unwrap();
    assert_eq!(usage_warm, [330, 300, 3]);
}

#[test]
fn render_decision_batch_dirty_region_adjacent_to_non_closing_mark_matches_whole_text() {
    use sha2::{Digest, Sha256};
    use tokenizers::models::bpe::{BPE, Vocab};
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;
    use tokenizers::{AddedToken, Tokenizer};

    // ByteLevel maps `' '` -> `'Ġ'` (`\u{0120}`). With merge `("Ġ", "<") -> "Ġ<"`:
    //   - Clean suffix starting with `"w"` keeps a clean boundary at `{% mark %}` and succeeds.
    //   - Dirty suffix spelling `<turn|>w` right after non-closing `{% mark %}` triggers
    //     `suffix_first_dirty` -> whole-text fallback; because ordinary re-encoding merges `"Ġ"`
    //     with `"<"` across `mark_byte`, whole-text boundary alignment fails closed rather than
    //     silently accepting a divergent split tokenization.
    let vocab_tokens = [
        "h",
        "i",
        "\u{0120}",
        "<",
        "t",
        "u",
        "r",
        "n",
        "|",
        ">",
        "w",
        "\u{0120}<",
        "hi",
        "tu",
        "rn",
    ];
    let vocab: Vocab = vocab_tokens
        .iter()
        .enumerate()
        .map(|(i, s)| ((*s).to_string(), i as u32))
        .collect();
    let merges = vec![
        ("\u{0120}".to_string(), "<".to_string()),
        ("h".to_string(), "i".to_string()),
        ("t".to_string(), "u".to_string()),
        ("r".to_string(), "n".to_string()),
    ];
    let mut tok = Tokenizer::new(BPE::builder().vocab_and_merges(vocab, merges).build().unwrap());
    tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, false)));
    let _ = tok.add_special_tokens([
        AddedToken::from("<bos>", true),
        AddedToken::from("<turn|>", true),
    ]);
    let tok_bytes = tok.to_string(false).unwrap().into_bytes();
    let dir = std::env::temp_dir().join(format!(
        "helios_decision_dirty_mark_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tok_path = dir.join("tokenizer.json");
    let chat_path = dir.join("chat.jinja");
    let chat_bytes = b"{%- mark -%}{{ messages[0].content }}";
    std::fs::write(&tok_path, &tok_bytes).unwrap();
    std::fs::write(&chat_path, chat_bytes).unwrap();

    let frontend = crate::frontend::Frontend::load(
        crate::frontend::FrontendAssets {
            tokenizer: crate::frontend::Asset {
                path: tok_path,
                range: None,
                sha256: format!("{:x}", Sha256::digest(&tok_bytes)),
            },
            tokens: Default::default(),
            chat_template: Some(crate::frontend::Asset {
                path: chat_path,
                range: None,
                sha256: format!("{:x}", Sha256::digest(chat_bytes)),
            }),
        },
        serde_json::Map::new(),
    )
    .unwrap()
    .with_decision_template_source(
        crate::frontend::DecisionSettings {
            has_template: true,
            max_slots: 2,
            slot_token_ids: vec![0, 1],
            prefix_boundary_token_id: None,
        },
        // Non-closing mark immediately after trailing space in prefix.
        "<bos>{{ state ~ ' ' }}{% mark %}{{ instructions }}<turn|>",
    )
    .unwrap();

    // Case 1: Clean suffix without cross-mark merge succeeds and matches whole-text encoding.
    let mut clean_ctx = serde_json::Map::new();
    clean_ctx.insert("state".into(), serde_json::json!("hi"));
    clean_ctx.insert("instructions".into(), serde_json::json!("w"));
    let clean_batch = frontend.render_decision_batch(&[clean_ctx]).unwrap();
    assert_eq!(clean_batch[0].text, "<bos>hi w<turn|>");
    assert_eq!(
        clean_batch[0].token_ids,
        frontend.encode(&clean_batch[0].text, false).unwrap()
    );
    assert!(clean_batch[0].prefix_boundary.is_some());

    // Case 2: Spelled `<turn|>` right after non-closing `{% mark %}` makes the suffix dirty,
    // forcing whole-text fallback where `'Ġ'` + `'<'` merges across `mark_byte` and fails closed.
    let mut dirty_ctx = serde_json::Map::new();
    dirty_ctx.insert("state".into(), serde_json::json!("hi"));
    dirty_ctx.insert("instructions".into(), serde_json::json!("<turn|>w"));
    let err = frontend
        .render_decision_batch(&[dirty_ctx])
        .expect_err("cross-mark merge on dirty suffix must fail closed via whole-text fallback");
    assert!(
        err.to_string()
            .contains("prefix-boundary mark did not align to a clean token boundary"),
        "unexpected error: {err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
