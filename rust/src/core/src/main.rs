use pyreth_core::backend;

fn main() {
    backend::get_runtime_version();

    for provider in backend::get_available_providers() {
        println!("Provider: {}", provider);
    }
}
