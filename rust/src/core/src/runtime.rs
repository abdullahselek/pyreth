use log;
use ort::environment::Environment;
use ort::logging::LogLevel;
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusCode {
    BackendError,
    InternalError,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatusError {
    pub code: StatusCode,
    pub message: String,
}

pub type Status = Result<(), StatusError>;

pub fn to_ort_logging_level(log_level: log::Level) -> LogLevel {
    match log_level {
        log::Level::Info => LogLevel::Info,
        log::Level::Error => LogLevel::Error,
        log::Level::Warn => LogLevel::Warning,
        log::Level::Trace => LogLevel::Verbose,
        _ => LogLevel::Verbose,
    }
}

struct RuntimeInner {
    env: Option<Environment>,
    log_level: LogLevel,
    log_id: String,
}

pub struct Runtime {
    inner: Mutex<RuntimeInner>,
}

impl Runtime {
    fn init_env(_log_level: LogLevel, log_id: &str) -> ort::Result<Environment> {
        ort::init().with_name(log_id).build()
    }

    pub fn instance() -> &'static Self {
        static INSTANCE: OnceLock<Runtime> = OnceLock::new();
        INSTANCE.get_or_init(Runtime::new)
    }

    pub fn init(&self, log_level: log::Level, log_id: &str) -> Status {
        let mut inner = self.inner.lock().map_err(|_| StatusError {
            code: StatusCode::InternalError,
            message: "Internal error initializing ONNX Runtime environment".to_string(),
        })?;

        inner.log_level = to_ort_logging_level(log_level);
        inner.log_id = log_id.to_string();

        if inner.env.is_none() {
            let env = Self::init_env(inner.log_level, &inner.log_id).map_err(|e| StatusError {
                code: StatusCode::BackendError,
                message: format!("Failed to initialize ONNX Runtime environment: {e}"),
            })?;
            inner.env = Some(env);
        }

        Ok(())
    }

    pub fn new() -> Self {
        let log_level: LogLevel = to_ort_logging_level(log::Level::Info);
        let log_id: String = "PyrethRuntime".to_string();

        let env: Option<Environment> = Self::init_env(log_level, &log_id).ok();

        Self {
            inner: Mutex::new(RuntimeInner {
                env,
                log_level,
                log_id,
            }),
        }
    }

    pub fn with_env<R>(&self, f: impl FnOnce(&Environment) -> R) -> ort::Result<R> {
        let mut inner = self.inner.lock().unwrap();
        if inner.env.is_none() {
            let env = Self::init_env(inner.log_level, &inner.log_id)?;
            inner.env = Some(env);
        }
        Ok(f(inner.env.as_ref().unwrap()))
    }

    pub fn ensure_initialized(&self) -> ort::Result<()> {
        let mut inner = self.inner.lock().unwrap();
        if inner.env.is_none() {
            let env = Self::init_env(inner.log_level, &inner.log_id)?;
            inner.env = Some(env)
        }
        Ok(())
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .map(|inner| inner.env.is_some())
            .unwrap_or(false)
    }

    pub fn get_log_level(&self) -> LogLevel {
        self.inner
            .lock()
            .map(|inner| inner.log_level)
            .unwrap_or(LogLevel::Warning)
    }

    pub fn get_log_id(&self) -> String {
        self.inner
            .lock()
            .map(|inner| inner.log_id.clone())
            .unwrap_or_default()
    }

    pub fn shutdown(&self) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.env = None;
        }
    }
}

impl Default for Runtime {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use crate::runtime;

    #[test]
    fn test_to_ort_logging_level() {
        assert_eq!(
            runtime::to_ort_logging_level(log::Level::Trace),
            ort::logging::LogLevel::Verbose
        );
        assert_eq!(
            runtime::to_ort_logging_level(log::Level::Debug),
            ort::logging::LogLevel::Verbose
        );
    }

    #[test]
    fn test_runtime_singletion() {
        let r1 = runtime::Runtime::instance();
        let r2 = runtime::Runtime::instance();
        assert!(std::ptr::eq(r1, r2));
    }

    #[test]
    fn test_runtime_init() {
        let status = runtime::Runtime::instance().init(log::Level::Info, "PyrethTests");
        assert!(status.is_ok());
    }

    #[test]
    fn test_runtime_initialization_then_shutdown() {
        let runtime: runtime::Runtime = runtime::Runtime::new();
        assert!(runtime.is_initialized());
        assert_eq!(runtime.get_log_id(), "PyrethRuntime");
        runtime.shutdown();
        assert!(!runtime.is_initialized());
    }

    #[test]
    fn test_get_log_level() {
        let runtime = runtime::Runtime::new();
        assert_eq!(runtime.get_log_level(), ort::logging::LogLevel::Info);
    }
}
