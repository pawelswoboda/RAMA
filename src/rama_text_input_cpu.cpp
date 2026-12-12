#define THRUST_DEVICE_SYSTEM THRUST_DEVICE_SYSTEM_CPP
#define THRUST_HOST_SYSTEM THRUST_HOST_SYSTEM_CPP

#include "rama_front_end.h"

int main(int argc, char** argv)
{
    multicut_solver_options opts;
    const int e = opts.from_cl(argc, argv);
    if (e != -1)
        return e;
    return rama_text_input<thrust::host_vector>(opts, "CPU");
}
