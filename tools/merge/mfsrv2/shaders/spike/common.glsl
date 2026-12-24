// SPDX-License-Identifier: Apache-2.0
// S1 spike stubs: generic contract-exercising ops (NOT Wronski math). Each stub mirrors the
// buffer shape and dispatch pattern of the real node it stands in for.
layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z = 1) in;
layout(constant_id = 0) const int WG_X = 8;
layout(constant_id = 1) const int WG_Y = 8;
