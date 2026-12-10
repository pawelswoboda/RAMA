#include "lifted_separators_test.h"

int main()
{
    run_all_lifted_separators_tests<thrust::device_vector>();
    return 0;
}
