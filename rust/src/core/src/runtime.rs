use log;
use ort::logging::LogLevel;

pub fn to_ort_logging_level(log_level: log::Level) -> LogLevel {
    match log_level {
        log::Level::Info => LogLevel::Info,
        log::Level::Error => LogLevel::Error,
        log::Level::Warn => LogLevel::Warning,
        log::Level::Trace => LogLevel::Verbose,
        _ => LogLevel::Verbose,
    }
}

pub struct Runtime;

impl Runtime {}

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
}
