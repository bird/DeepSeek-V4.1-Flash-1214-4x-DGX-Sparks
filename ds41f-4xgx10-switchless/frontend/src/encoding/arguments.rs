//! OpenAI argument fragments. The ordinary parser still owns the invoke and
//! supplies the authoritative, complete JSON. Never reserialize a growing body.
use super::{param_header, to_json, Phase, StreamParser, Value};

#[derive(Default)]
pub(crate) struct ArgumentStream {
    prefix: String,
    field: usize,
    consumed: usize,
}

impl ArgumentStream {
    pub(crate) fn started(&self) -> bool {
        !self.prefix.is_empty()
    }

    // Append one field or part of it. Quoting a new string slice separately
    // is safe because the tokenizer hands the parser complete Unicode scalars.
    fn append(&mut self, key: &str, flag: &str, value: &str, closed: bool) {
        if self.consumed == 0 {
            self.prefix.push_str(if self.field == 0 { "{" } else { ", " });
            self.prefix.push_str(&to_json(&Value::String(key.to_owned())));
            self.prefix.push_str(": ");
            if flag == "true" {
                self.prefix.push('"');
            }
        }
        let new = &value[self.consumed..];
        if flag == "true" {
            let quoted = to_json(&Value::String(new.to_owned()));
            self.prefix.push_str(&quoted[1..quoted.len() - 1]);
            if closed {
                self.prefix.push('"');
            }
        } else {
            self.prefix.push_str(new);
        }
        if closed {
            self.field += 1;
            self.consumed = 0;
        } else {
            self.consumed = value.len();
        }
    }

    pub(crate) fn advance<'a>(&mut self, p: &'a StreamParser) -> Option<(usize, &'a str, String)> {
        if p.phase != Phase::Param {
            return None;
        }
        let raw = &p.buf[p.pos..];
        // Bound speculative header work. Unusually long keys still go through
        // the complete parser, which has no such limit.
        let head = raw.floor_char_boundary(raw.len().min(1024));
        let (key, flag, body) = param_header(&raw[..head])?;
        let value = &raw[head - body.len()..];
        // match_param accepts both '<' and '<\n' immediately before PARAM_END.
        let keep = StreamParser::holdback(value, &["</｜DSML｜ parameter", "<\n/｜DSML｜ parameter"]);
        let safe = &value[..value.len() - keep];
        let offset = if self.field == p.args.len() { self.consumed } else { 0 };
        // Coalesce small token batches, limiting JSON reparsing by clients.
        // Short calls still arrive as one ordinary tool-call event.
        if safe.len() < offset + 64 {
            return None;
        }
        let before = self.prefix.len();
        for (name, value, flag) in &p.args[self.field..] {
            self.append(name, flag, value, true);
        }
        self.append(key, flag, safe, false);
        Some((p.calls, &p.name, self.prefix[before..].to_owned()))
    }

    pub(crate) fn complete<'a>(&mut self, full: &'a str) -> Result<Option<&'a str>, &'static str> {
        if !self.started() {
            return Ok(None);
        }
        let rest = full.strip_prefix(&self.prefix).ok_or("inconsistent streamed tool arguments")?;
        *self = Self::default();
        Ok(Some(rest))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::{parse_message_from_completion_text, render_tool_calls, Delta, Encoding, ThinkingMode};
    use serde_json::json;

    fn check_typed_edits(edits: &str, valid: bool) {
        // Insert the exact spelling without passing the test value through Value.
        let body = "x".repeat(80);
        let text = render_tool_calls(&[(json!("edit"), json!({"body": body, "edits": null}))])
            .replace(">null<", &format!(">{edits}<"));
        let mut parser = StreamParser::new(ThinkingMode::Chat);
        parser.incremental_tools = true;
        let mut state = ArgumentStream::default();
        let mut partial = String::new();
        let mut out = Vec::new();
        for c in text.chars() {
            parser.push(&c.to_string(), &mut out);
            if let Some((i, name, piece)) = state.advance(&parser) {
                assert_eq!((i, name), (0, "edit"));
                partial.push_str(&piece);
            }
        }
        assert!(state.started(), "body must stream before edits closes");
        if !valid {
            assert!(!parser.tool_block_closed() && parser.tool_calls_seen() == 0, "accepted {edits:?}");
            assert!(matches!(out.first(), Some(Delta::Content(_))));
            return;
        }
        let whole = parse_message_from_completion_text(&text, ThinkingMode::Chat, Encoding::V41_1214).unwrap();
        assert_eq!(whole.tool_calls, [("edit".into(), format!(r#"{{"body": "{body}", "edits": {edits}}}"#))]);
        let [Delta::ToolCall(0, name, full)] = out.as_slice() else { panic!("rejected {edits:?}") };
        partial.push_str(state.complete(full).unwrap().unwrap());
        assert_eq!(whole.tool_calls, [(name.clone(), partial)]);
        assert!(parser.tool_block_closed() && !state.started());
    }

    #[test]
    fn typed_json_deep_arrays_match_nonstream() {
        check_typed_edits(&format!("{}0{}", "[".repeat(128), "]".repeat(128)), true);
    }

    #[test]
    fn typed_json_private_number_key_matches_nonstream() {
        check_typed_edits(r#"[{"$serde_json::private::Number":true}]"#, true);
    }

    #[test]
    fn typed_json_preserves_numbers_whitespace_and_escapes() {
        check_typed_edits(" \t-123456789012345678901234567890123456789012345678901234567890.000E+0900\r\n", true);
        check_typed_edits(r#"["\uD83d\uDE00", "\\uD800", {"\ud834\udd1e":"\u0000"}]"#, true);
    }

    #[test]
    fn typed_json_rejects_malformed_or_extra_values() {
        for edits in ["", "[0,]", "[0", "01", "1e+", "null true", r#"[], "sibling":true"#,
                      "[\"a\x01b\"]", r#"["\q"]"#, r#""\uD800""#, r#"{"\udfff":0}"#, r#""\ud800x\udc00""#] {
            check_typed_edits(edits, false);
        }
    }

    #[test]
    fn every_split_reassembles_the_same_parallel_calls() {
        let body = "雪🌿\n\t\r\u{0}\u{8}\u{c}\\\"<div>\n</｜DSML｜ par!".repeat(6);
        let edit = json!({"path": "", "a\"bc": body, "n": 123, "edits": [{"x": body}], "ok": true, "end": body});
        let input = [(json!("fs::edit"), edit), (json!("ping"), json!({})),
                     (json!("write"), json!({"data": body}))];
        let text = render_tool_calls(&input);
        for (split, _) in text.char_indices() {
            let mut parser = StreamParser::new(ThinkingMode::Chat);
            parser.incremental_tools = true;
            let mut state = ArgumentStream::default();
            let mut partial = String::new();
            let mut calls = 0;
            for chunk in [&text[..split], &text[split..]] {
                let mut deltas = Vec::new();
                parser.push(chunk, &mut deltas);
                for d in deltas {
                    let Delta::ToolCall(i, name, full) = d else { panic!("unexpected {d:?}") };
                    assert_eq!((i, json!(name)), (calls, input[calls].0.clone()));
                    partial.push_str(state.complete(&full).unwrap().unwrap_or(&full));
                    assert_eq!(partial, to_json(&input[i].1));
                    partial.clear();
                    calls += 1;
                }
                if let Some((i, name, piece)) = state.advance(&parser) {
                    assert_eq!(i, calls);
                    assert_eq!(name, input[i].0.as_str().unwrap());
                    partial.push_str(&piece);
                    assert!(to_json(&input[i].1).starts_with(&partial));
                }
            }
            assert_eq!(calls, input.len());
            assert!(parser.tool_block_closed() && !state.started());
        }
    }

    #[test]
    fn one_scalar_at_a_time_including_partial_close_markers() {
        let body = "a".repeat(63) + "<\n/｜DSML｜ par!" + &"b".repeat(255);
        let obj = json!({"body": body, "edits": [body], "tail": body});
        let text = render_tool_calls(&[(json!("write"), obj.clone())]).replace("</｜DSML｜ parameter", "<\n/｜DSML｜ parameter");
        let mut parser = StreamParser::new(ThinkingMode::Chat);
        let mut state = ArgumentStream::default();
        let mut pieces = Vec::new();
        for c in text.chars() {
            let mut out = Vec::new();
            parser.push(&c.to_string(), &mut out);
            for d in out {
                let Delta::ToolCall(0, _, full) = d else { panic!("unexpected delta") };
                assert!(pieces.len() > 10);
                pieces.push(state.complete(&full).unwrap().unwrap().to_owned());
            }
            if let Some((_, _, piece)) = state.advance(&parser) {
                pieces.push(piece);
            }
        }
        assert_eq!(pieces.concat(), to_json(&obj));
    }
}
