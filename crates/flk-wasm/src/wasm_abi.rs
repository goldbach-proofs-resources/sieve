//! WebAssembly linear-memory ABI for `flk-wasm` (`cdylib` + `rlib`).
//!
//! Hosts (Node.js, browsers, Deno, Wasmtime) interact with the compiled `flk_wasm.wasm` module
//! via integer buffer and session handles without requiring `wasm-bindgen`, `serde`, or any
//! `unsafe` blocks or raw pointer dereferences (crate-level `#![deny(unsafe_code)]`, with
//! `#[allow(unsafe_code)]` scoped exclusively to each individual `#[no_mangle]` WASM32 export):
//! 1. Allocate an input buffer with `flk_wasm_buf_alloc(len)` -> `handle` (1-indexed, `0` on failure).
//! 2. Obtain its linear-memory offset via `flk_wasm_buf_ptr(handle)` and copy bytes directly into
//!    `new Uint8Array(instance.exports.memory.buffer, ptr, len)`.
//! 3. Invoke a verification entrypoint (`flk_wasm_verify_ndjson`, `flk_wasm_session_check_kproof`,
//!    etc.), which returns a newly allocated result buffer handle holding UTF-8 JSON.
//! 4. Read result JSON via `flk_wasm_buf_ptr(res)` / `flk_wasm_buf_len(res)` and release buffers
//!    with `flk_wasm_buf_free(handle)`.

use crate::{
    verify_kproof_outcome, verify_ndjson_direct_outcome, verify_olean_bytes, verify_snapshot_bytes,
    VerifyResult, VerifyStatus, WasmSession,
};

/// Upper bound on any single allocated WASM transport buffer (`256 MiB`).
pub const MAX_WASM_BUF_BYTES: usize = 256 * 1024 * 1024;

/// Maximum simultaneous live buffer handles to bound host memory abuse.
const MAX_LIVE_BUFFERS: usize = 4096;

/// Maximum simultaneous live stateful sessions.
const MAX_LIVE_SESSIONS: usize = 256;

fn json_escape_into(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn encode_result_json(res: &VerifyResult, axioms: Option<&[String]>) -> Vec<u8> {
    let status_name = match res.status {
        VerifyStatus::Accepted => "accepted",
        VerifyStatus::Rejected => "rejected",
        VerifyStatus::Declined => "declined",
    };
    let mut out = String::with_capacity(128 + res.message.len());
    out.push_str("{\"status\":");
    out.push_str(&(res.status as i32).to_string());
    out.push_str(",\"status_name\":");
    json_escape_into(&mut out, status_name);
    out.push_str(",\"message\":");
    json_escape_into(&mut out, &res.message);
    out.push_str(",\"total_decls\":");
    out.push_str(&res.total_decls.to_string());
    out.push_str(",\"safe_checked\":");
    out.push_str(&res.safe_checked.to_string());
    if let Some(ax) = axioms {
        out.push_str(",\"used_axioms\":[");
        for (i, name) in ax.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            json_escape_into(&mut out, name);
        }
        out.push(']');
    }
    out.push('}');
    out.into_bytes()
}

fn invalid_handle_result(detail: &str) -> VerifyResult {
    VerifyResult {
        status: VerifyStatus::Rejected,
        message: format!("WASM_INVALID_HANDLE: {detail}"),
        total_decls: 0,
        safe_checked: 0,
    }
}

/// Safe linear-memory handle table backing the exported `flk_wasm_*` ABI.
#[derive(Default)]
pub struct WasmAbiState {
    buffers: Vec<Option<Vec<u8>>>,
    sessions: Vec<Option<WasmSession>>,
    last_error: Option<VerifyResult>,
}

impl WasmAbiState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn version_alloc(&mut self) -> u32 {
        self.insert_buf(env!("CARGO_PKG_VERSION").as_bytes().to_vec())
    }

    pub fn buf_alloc(&mut self, len: u32) -> u32 {
        let len_usize = len as usize;
        if len_usize > MAX_WASM_BUF_BYTES || !self.has_free_buf_slot() {
            return 0;
        }
        let mut buf = Vec::new();
        if buf.try_reserve_exact(len_usize).is_err() {
            return 0;
        }
        buf.resize(len_usize, 0);
        self.insert_buf(buf)
    }

    pub fn buf_ptr(&mut self, handle: u32) -> usize {
        let Some(buf) = self.buf_mut(handle) else {
            return 0;
        };
        buf.as_mut_ptr() as usize
    }

    pub fn buf_len(&self, handle: u32) -> u32 {
        let Some(buf) = self.buf_ref(handle) else {
            return 0;
        };
        u32::try_from(buf.len()).unwrap_or(u32::MAX)
    }

    pub fn buf_free(&mut self, handle: u32) {
        if let Some(slot) = handle
            .checked_sub(1)
            .and_then(|i| self.buffers.get_mut(i as usize))
        {
            *slot = None;
        }
    }

    pub fn buf_as_slice(&self, handle: u32) -> Option<&[u8]> {
        self.buf_ref(handle).map(Vec::as_slice)
    }

    pub fn buf_as_mut_slice(&mut self, handle: u32) -> Option<&mut [u8]> {
        self.buf_mut(handle).map(Vec::as_mut_slice)
    }

    pub fn take_last_error(&mut self) -> u32 {
        let res = self.last_error.take().unwrap_or(VerifyResult {
            status: VerifyStatus::Accepted,
            message: String::new(),
            total_decls: 0,
            safe_checked: 0,
        });
        self.insert_buf(encode_result_json(&res, None))
    }

    pub fn verify_ndjson(
        &mut self,
        buf_handle: u32,
        strict_arena: bool,
        check_builtins: bool,
    ) -> u32 {
        let Some(bytes) = self.buf_ref(buf_handle) else {
            return self.insert_buf(encode_result_json(
                &invalid_handle_result("invalid input buffer handle"),
                Some(&[]),
            ));
        };
        let (outcome, stats, axioms) =
            verify_ndjson_direct_outcome(bytes, strict_arena, check_builtins, 1);
        let res = VerifyResult::from_outcome(outcome, stats.total_decls, stats.safe_checked);
        self.insert_buf(encode_result_json(&res, Some(&axioms)))
    }

    pub fn verify_kproof(&mut self, buf_handle: u32, check_builtins: bool) -> u32 {
        let Some(bytes) = self.buf_ref(buf_handle) else {
            return self.insert_buf(encode_result_json(
                &invalid_handle_result("invalid input buffer handle"),
                Some(&[]),
            ));
        };
        let (outcome, stats, axioms) = verify_kproof_outcome(bytes, check_builtins, 1, true);
        let res = VerifyResult::from_outcome(outcome, stats.total_decls, stats.safe_checked);
        self.insert_buf(encode_result_json(&res, Some(&axioms)))
    }

    pub fn verify_olean(
        &mut self,
        buf_handle: u32,
        strict_arena: bool,
        check_builtins: bool,
    ) -> u32 {
        let Some(bytes) = self.buf_ref(buf_handle) else {
            return self.insert_buf(encode_result_json(
                &invalid_handle_result("invalid input buffer handle"),
                None,
            ));
        };
        let res = verify_olean_bytes(bytes, strict_arena, check_builtins);
        self.insert_buf(encode_result_json(&res, None))
    }

    pub fn verify_snapshot(&mut self, buf_handle: u32) -> u32 {
        let Some(bytes) = self.buf_ref(buf_handle) else {
            return self.insert_buf(encode_result_json(
                &invalid_handle_result("invalid input buffer handle"),
                None,
            ));
        };
        let res = verify_snapshot_bytes(bytes);
        self.insert_buf(encode_result_json(&res, None))
    }

    pub fn session_new_empty(&mut self, strict_arena: bool) -> u32 {
        self.last_error = None;
        self.insert_session(WasmSession::new_empty(strict_arena))
    }

    pub fn session_from_ndjson(
        &mut self,
        buf_handle: u32,
        strict_arena: bool,
        check_builtins: bool,
    ) -> u32 {
        let Some(bytes) = self.buf_ref(buf_handle) else {
            self.last_error = Some(invalid_handle_result("invalid input buffer handle"));
            return 0;
        };
        match WasmSession::from_ndjson_bytes(bytes, strict_arena, check_builtins) {
            Ok(sess) => {
                self.last_error = None;
                self.insert_session(sess)
            }
            Err(err) => {
                self.last_error = Some(err);
                0
            }
        }
    }

    pub fn session_from_olean(
        &mut self,
        buf_handle: u32,
        strict_arena: bool,
        check_builtins: bool,
    ) -> u32 {
        let Some(bytes) = self.buf_ref(buf_handle) else {
            self.last_error = Some(invalid_handle_result("invalid input buffer handle"));
            return 0;
        };
        match WasmSession::from_olean_bytes(bytes, strict_arena, check_builtins) {
            Ok(sess) => {
                self.last_error = None;
                self.insert_session(sess)
            }
            Err(err) => {
                self.last_error = Some(err);
                0
            }
        }
    }

    pub fn session_from_snapshot(&mut self, buf_handle: u32, allow_lazy_v2: bool) -> u32 {
        let Some(bytes) = self.buf_ref(buf_handle) else {
            self.last_error = Some(invalid_handle_result("invalid input buffer handle"));
            return 0;
        };
        match WasmSession::from_snapshot_bytes_with_options(bytes, allow_lazy_v2) {
            Ok(sess) => {
                self.last_error = None;
                self.insert_session(sess)
            }
            Err(err) => {
                self.last_error = Some(err);
                0
            }
        }
    }

    pub fn session_base_decls(&self, session_handle: u32) -> u32 {
        let Some(sess) = self.session_ref(session_handle) else {
            return 0;
        };
        u32::try_from(sess.base_decls()).unwrap_or(u32::MAX)
    }

    pub fn session_check_kproof(
        &mut self,
        session_handle: u32,
        buf_handle: u32,
        check_builtins: bool,
    ) -> u32 {
        let Some(bytes_idx) = buf_handle.checked_sub(1).map(|i| i as usize) else {
            return self.insert_buf(encode_result_json(
                &invalid_handle_result("invalid kproof buffer handle"),
                Some(&[]),
            ));
        };
        let Some(sess_idx) = session_handle.checked_sub(1).map(|i| i as usize) else {
            return self.insert_buf(encode_result_json(
                &invalid_handle_result("invalid session handle"),
                Some(&[]),
            ));
        };
        let Some(bytes) = self.buffers.get(bytes_idx).and_then(Option::as_deref) else {
            return self.insert_buf(encode_result_json(
                &invalid_handle_result("dangling kproof buffer handle"),
                Some(&[]),
            ));
        };
        let Some(sess) = self.sessions.get_mut(sess_idx).and_then(Option::as_mut) else {
            return self.insert_buf(encode_result_json(
                &invalid_handle_result("dangling session handle"),
                Some(&[]),
            ));
        };
        let (res, axioms) = sess.check_kproof_bytes_with_axioms(bytes, check_builtins);
        self.insert_buf(encode_result_json(&res, Some(&axioms)))
    }

    pub fn session_free(&mut self, session_handle: u32) {
        if let Some(slot) = session_handle
            .checked_sub(1)
            .and_then(|i| self.sessions.get_mut(i as usize))
        {
            *slot = None;
        }
    }

    fn buf_ref(&self, handle: u32) -> Option<&Vec<u8>> {
        handle
            .checked_sub(1)
            .and_then(|i| self.buffers.get(i as usize))
            .and_then(Option::as_ref)
    }

    fn buf_mut(&mut self, handle: u32) -> Option<&mut Vec<u8>> {
        handle
            .checked_sub(1)
            .and_then(|i| self.buffers.get_mut(i as usize))
            .and_then(Option::as_mut)
    }

    fn session_ref(&self, handle: u32) -> Option<&WasmSession> {
        handle
            .checked_sub(1)
            .and_then(|i| self.sessions.get(i as usize))
            .and_then(Option::as_ref)
    }

    fn has_free_buf_slot(&self) -> bool {
        self.buffers.len() < MAX_LIVE_BUFFERS || self.buffers.iter().any(Option::is_none)
    }

    fn insert_buf(&mut self, buf: Vec<u8>) -> u32 {
        for (idx, slot) in self.buffers.iter_mut().enumerate() {
            if slot.is_none() {
                *slot = Some(buf);
                return (idx + 1) as u32;
            }
        }
        if self.buffers.len() >= MAX_LIVE_BUFFERS {
            return 0;
        }
        self.buffers.push(Some(buf));
        self.buffers.len() as u32
    }

    fn insert_session(&mut self, sess: WasmSession) -> u32 {
        for (idx, slot) in self.sessions.iter_mut().enumerate() {
            if slot.is_none() {
                *slot = Some(sess);
                return (idx + 1) as u32;
            }
        }
        if self.sessions.len() >= MAX_LIVE_SESSIONS {
            self.last_error = Some(invalid_handle_result("session handle limit reached"));
            return 0;
        }
        self.sessions.push(Some(sess));
        self.sessions.len() as u32
    }
}

// Zero-`unsafe`-block WASM32 ABI exports: no `unsafe` blocks or raw pointer dereferences exist
// in this module; `#[allow(unsafe_code)]` is narrowly scoped to each `#[no_mangle]` symbol export.
#[cfg(target_arch = "wasm32")]
mod wasm32_exports {
    use super::WasmAbiState;
    use std::cell::RefCell;

    thread_local! {
        static STATE: RefCell<WasmAbiState> = RefCell::new(WasmAbiState::new());
    }

    fn with_state<R>(f: impl FnOnce(&mut WasmAbiState) -> R) -> R {
        STATE.with(|cell| f(&mut cell.borrow_mut()))
    }

    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn flk_wasm_version_alloc() -> u32 {
        with_state(|s| s.version_alloc())
    }

    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn flk_wasm_buf_alloc(len: u32) -> u32 {
        with_state(|s| s.buf_alloc(len))
    }

    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn flk_wasm_buf_ptr(handle: u32) -> u32 {
        with_state(|s| s.buf_ptr(handle) as u32)
    }

    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn flk_wasm_buf_len(handle: u32) -> u32 {
        with_state(|s| s.buf_len(handle))
    }

    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn flk_wasm_buf_free(handle: u32) {
        with_state(|s| s.buf_free(handle));
    }

    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn flk_wasm_take_last_error() -> u32 {
        with_state(|s| s.take_last_error())
    }

    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn flk_wasm_verify_ndjson(
        buf_handle: u32,
        strict_arena: u32,
        check_builtins: u32,
    ) -> u32 {
        with_state(|s| s.verify_ndjson(buf_handle, strict_arena != 0, check_builtins != 0))
    }

    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn flk_wasm_verify_kproof(buf_handle: u32, check_builtins: u32) -> u32 {
        with_state(|s| s.verify_kproof(buf_handle, check_builtins != 0))
    }

    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn flk_wasm_verify_olean(
        buf_handle: u32,
        strict_arena: u32,
        check_builtins: u32,
    ) -> u32 {
        with_state(|s| s.verify_olean(buf_handle, strict_arena != 0, check_builtins != 0))
    }

    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn flk_wasm_verify_snapshot(buf_handle: u32) -> u32 {
        with_state(|s| s.verify_snapshot(buf_handle))
    }

    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn flk_wasm_session_new_empty(strict_arena: u32) -> u32 {
        with_state(|s| s.session_new_empty(strict_arena != 0))
    }

    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn flk_wasm_session_from_ndjson(
        buf_handle: u32,
        strict_arena: u32,
        check_builtins: u32,
    ) -> u32 {
        with_state(|s| s.session_from_ndjson(buf_handle, strict_arena != 0, check_builtins != 0))
    }

    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn flk_wasm_session_from_olean(
        buf_handle: u32,
        strict_arena: u32,
        check_builtins: u32,
    ) -> u32 {
        with_state(|s| s.session_from_olean(buf_handle, strict_arena != 0, check_builtins != 0))
    }

    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn flk_wasm_session_from_snapshot(buf_handle: u32, allow_lazy_v2: u32) -> u32 {
        with_state(|s| s.session_from_snapshot(buf_handle, allow_lazy_v2 != 0))
    }

    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn flk_wasm_session_base_decls(session_handle: u32) -> u32 {
        with_state(|s| s.session_base_decls(session_handle))
    }

    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn flk_wasm_session_check_kproof(
        session_handle: u32,
        buf_handle: u32,
        check_builtins: u32,
    ) -> u32 {
        with_state(|s| s.session_check_kproof(session_handle, buf_handle, check_builtins != 0))
    }

    #[allow(unsafe_code)]
    #[no_mangle]
    pub extern "C" fn flk_wasm_session_free(session_handle: u32) {
        with_state(|s| s.session_free(session_handle));
    }
}
