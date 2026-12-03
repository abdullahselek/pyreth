#include <gtest/gtest.h>

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define PYRETH_TSAN_ENABLED 1
#endif
#endif
#if !defined(PYRETH_TSAN_ENABLED) && defined(__SANITIZE_THREAD__)
#define PYRETH_TSAN_ENABLED 1
#endif

#ifdef PYRETH_TSAN_ENABLED
// ThreadSanitizer default suppressions, compiled into the test binary so they apply
// regardless of how the tests are launched (ctest, CI, or directly).
//
// The prebuilt ONNX Runtime shared library is not TSan-instrumented. On Linux, ORT 1.19.x
// implements its internal `OrtMutex` on top of nsync (futex + raw atomics), which TSan cannot
// observe. Concurrent `Ort::Session::Run()` calls on the same session therefore reuse
// internally-synchronized allocations across threads (operator new on one thread, operator
// delete on another, both inside libonnxruntime), which TSan reports as false-positive races.
// Only stacks that pass through libonnxruntime are suppressed; races in Pyreth code are still
// reported.
extern "C" const char* __tsan_default_suppressions() {
  return "race:libonnxruntime.so\n"
         "race:libonnxruntime.dylib\n";
}
#endif

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
