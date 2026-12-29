// addPoint changes enterpoint_node_ and maxlevel_ together while it holds `global`.
// An update must wait for that lock before it reads them. Otherwise it can see the new
// level with the old entry point and follow links that the old entry point does not have.

#include "../../hnswlib/hnswlib.h"

#include <atomic>
#include <chrono>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

int main()
{
    const int dim = 4;
    const int count = 10;

    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> index(&space, count);
    for (int i = 0; i < count; i++)
    {
        std::vector<float> point(dim, static_cast<float>(i));
        index.addPoint(point.data(), i);
    }

    std::atomic<bool> started{false};
    std::atomic<bool> updated{false};

    // Stand in for an addPoint that is about to change the entry point and the level.
    std::unique_lock<std::mutex> lock(index.global);
    std::thread update([&]
    {
        std::vector<float> point(dim, 0.5f);
        started = true;
        index.addPoint(point.data(), 3);
        updated = true;
    });

    while (!started)
        std::this_thread::yield();
    // Without the lock, the update of such a small index ends well within this time.
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    const bool waited = !updated;

    lock.unlock();
    update.join();

    // The build defines NDEBUG, so assert() would check nothing here.
    if (!waited)
    {
        std::cerr << "updatePoint read the entry point without waiting for `global`" << std::endl;
        return 1;
    }
    if (index.getDataByLabel<float>(3) != std::vector<float>(dim, 0.5f))
    {
        std::cerr << "the update was lost" << std::endl;
        return 1;
    }

    std::cout << "Test update_entry_point_test ok" << std::endl;
    return 0;
}
