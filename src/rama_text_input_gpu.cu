#include "rama_front_end.h"

int main(int argc, char** argv)
{
    multicut_solver_options opts;
    const int e = opts.from_cl(argc, argv);
    if (e != -1)
        return e;
    initialize_gpu(opts.verbose);
    return rama_text_input<thrust::device_vector>(opts, "GPU");
}
