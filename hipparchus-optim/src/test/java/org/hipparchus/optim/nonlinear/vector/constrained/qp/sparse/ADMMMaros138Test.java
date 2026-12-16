/*
 * Licensed to the Hipparchus project under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The Hipparchus project licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.hipparchus.optim.nonlinear.vector.constrained.qp.sparse;

import java.util.Set;

import org.hipparchus.optim.nonlinear.vector.constrained.SparseADMMQPOption;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

/** Run the 138 Maros–Mészáros problems with the sparse ADMM solver. */
class ADMMMaros138Test {

    @Test
    void testMaros138() {
        Assumptions.assumeFalse(Boolean.getBoolean("qp.sparse.skip138"), "Benchmark disabled");
        final SparseADMMQPOption option = new SparseADMMQPOption();
        option.setEpsAbs(1.0e-9);
        option.setEpsRel(1.0e-12);
        option.setRhoUpdateFactor(SparseADMMQPOption.DEFAULT_RHO_UPDATE_FACTOR);
        ADMMMarosBenchmark.run(138, Set.of(), option);
    }
}
