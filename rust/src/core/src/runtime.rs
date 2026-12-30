use log;
use ort::environment::Environment;
use ort::logging::LogLevel;
use std::sync::Mutex;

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

    pub fn new() -> Self {
        let log_level: LogLevel = to_ort_logging_level(log::Level::Warn);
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

    pub fn ensure_initialized(&self) -> ort::Result<()> {
        let mut inner = self.inner.lock().unwrap();
        if inner.env.is_none() {
            let env = Self::init_env(inner.log_level, &inner.log_id)?;
            inner.env = Some(env)
        }
        Ok(())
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
    fn test_runtime_initialize_by_default() {
        let runtime: runtime::Runtime = runtime::Runtime::default();
        assert!(runtime.ensure_initialized().is_ok());
    }

    #[test]
    fn test_runtime_initialization() {
        let runtime: runtime::Runtime = runtime::Runtime::new();
        assert!(runtime.ensure_initialized().is_ok());
    }
}
