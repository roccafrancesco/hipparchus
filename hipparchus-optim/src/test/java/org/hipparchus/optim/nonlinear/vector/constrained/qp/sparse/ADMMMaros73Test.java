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

/** Run the 73 Maros–Mészáros problems with the sparse ADMM solver. */
class ADMMMaros73Test {

    /** Fixed comparison set shared with the dense QP benchmark. */
    private static final Set<String> PROBLEMS = Set.of(
            "CVXQP1_M", "CVXQP1_S", "CVXQP2_M", "CVXQP2_S", "CVXQP3_M", "CVXQP3_S", "DPKLO1", "DUAL1",
            "DUAL2", "DUAL3", "DUAL4", "DUALC1", "DUALC2", "DUALC5", "DUALC8", "GENHS28", "GOULDQP2",
            "GOULDQP3", "HS118", "HS21", "HS268", "HS35", "HS35MOD", "HS51", "HS52", "HS53", "HS76",
            "KSIP", "LOTSCHD", "MOSARQP2", "PRIMAL1", "PRIMAL2", "PRIMAL3", "PRIMALC1", "PRIMALC2",
            "PRIMALC5", "PRIMALC8", "QADLITTL", "QAFIRO", "QBANDM", "QBEACONF", "QBORE3D", "QBRANDY",
            "QCAPRI", "QE226", "QETAMACR", "QFFFFF80", "QFORPLAN", "QGROW15", "QGROW22", "QGROW7",
            "QISRAEL", "QPCBLEND", "QPCBOEI1", "QPCBOEI2", "QPCSTAIR", "QPTEST", "QRECIPE", "QSC205",
            "QSCAGR25", "QSCAGR7", "QSCFXM1", "QSCFXM2", "QSCORPIO", "QSCSD1", "QSCTAP1", "QSHARE1B",
            "QSHARE2B", "QSTAIR", "S268", "TAME", "VALUES", "ZECEVIC2");

    @Test
    void testMaros73() {
        Assumptions.assumeFalse(Boolean.getBoolean("qp.sparse.skip73"), "Benchmark disabled");
        final SparseADMMQPOption option = new SparseADMMQPOption();
        option.setEpsAbs(1.0e-9);
        option.setEpsRel(1.0e-12);
        option.setRhoUpdateFactor(SparseADMMQPOption.DEFAULT_RHO_UPDATE_FACTOR);
        ADMMMarosBenchmark.run(73, PROBLEMS, option);
    }
}
