#include <mutex>
#include <thread>

int main(int argc, char**) {
    if (argc != 1 && argc != 2) {
        return 2;
    }
    std::mutex mutex;
    int value = 0;
    const auto increment = [&] {
        for (int i = 0; i < 1000; ++i) {
            if (argc == 1) {
                const std::lock_guard lock(mutex);
                ++value;
            } else {
                // Intentional race: both threads access the same int without synchronization.
                ++value;
            }
        }
    };
    std::thread first(increment);
    std::thread second(increment);
    first.join();
    second.join();
    return argc == 1 && value != 2000 ? 3 : 0;
}
