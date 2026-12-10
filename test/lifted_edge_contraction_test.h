#pragma once

#include "lifted_edge_contraction.h"
#include "test.h"
#include <vector>
#include <iostream>

template<template<typename> class VectorType>
void test_lec_triangle_merge()
{
    // Repulsive base edges 0-1, 1-2 (-1 each), attractive lifted edge 0-2 (+3): merging the triangle
    // gains 1, no single base edge is attractive.
    std::vector<int> bt = {0, 1}, bh = {1, 2}, lt = {0}, lh = {2};
    std::vector<float> bc = {-1.0f, -1.0f}, lc = {3.0f};
    Graph<VectorType> base_G(3, bt.begin(), bt.end(), bh.begin(), bh.end(), bc.begin(), bc.end());
    Graph<VectorType> lifted_G(3, lt.begin(), lt.end(), lh.begin(), lh.end(), lc.begin(), lc.end());
    auto [mapping, nr] = find_lifted_triangle_contraction_mapping<VectorType>(base_G, lifted_G, false);
    test(nr == 2, "lec_triangle: two base edges contracted");
    std::vector<int> m(mapping.size());
    thrust::copy(mapping.begin(), mapping.end(), m.begin());
    test(m.size() == 3 && m[0] == m[1] && m[1] == m[2], "lec_triangle: all three nodes merged");
}

template<template<typename> class VectorType>
void test_lec_triangle_no_gain()
{
    // Same with lifted cost +1.5: the triangle costs -0.5, no merge.
    std::vector<int> bt = {0, 1}, bh = {1, 2}, lt = {0}, lh = {2};
    std::vector<float> bc = {-1.0f, -1.0f}, lc = {1.5f};
    Graph<VectorType> base_G(3, bt.begin(), bt.end(), bh.begin(), bh.end(), bc.begin(), bc.end());
    Graph<VectorType> lifted_G(3, lt.begin(), lt.end(), lh.begin(), lh.end(), lc.begin(), lc.end());
    auto [mapping, nr] = find_lifted_triangle_contraction_mapping<VectorType>(base_G, lifted_G, false);
    test(nr == 0, "lec_triangle_no_gain: nothing contracted");
}

template<template<typename> class VectorType>
void run_all_lifted_edge_contraction_tests()
{
    test_lec_triangle_merge<VectorType>();
    std::cout << "test_lec_triangle_merge passed\n";

    test_lec_triangle_no_gain<VectorType>();
    std::cout << "test_lec_triangle_no_gain passed\n";

    std::cout << "All lifted_edge_contraction tests passed!\n";
}
