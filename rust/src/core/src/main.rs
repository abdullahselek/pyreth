use pyreth_core::backend::Backend;

fn main() {
    Backend::get_runtime_version();

    for provider in Backend::get_available_providers() {
        println!("Provider: {}", provider);
    }

    for exec_provider in Backend::get_available_execution_providers() {
        println!("Excution provider: {}", exec_provider);
    }
}
