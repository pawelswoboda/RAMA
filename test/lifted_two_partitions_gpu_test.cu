#include "lifted_two_partitions_test.h"

int main()
{
    run_all_lifted_two_partitions_tests<thrust::device_vector>();
    return 0;
}
