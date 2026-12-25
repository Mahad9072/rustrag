use rustrag::server::{json_escape, json_string, json_usize};

#[test]
fn json_helpers_round_trip() {
    let body = r#"{"query":"what about \"prices\"?\nاردو","top":3}"#;
    assert_eq!(json_string(body, "query").unwrap(), "what about \"prices\"?\nاردو");
    assert_eq!(json_usize(body, "top"), Some(3));
    assert_eq!(json_escape("a\"b\nc"), "a\\\"b\\nc");
    assert_eq!(json_string("{}", "query"), None);
}
