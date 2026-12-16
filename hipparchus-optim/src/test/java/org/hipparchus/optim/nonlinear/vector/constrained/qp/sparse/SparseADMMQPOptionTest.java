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

import org.hipparchus.exception.MathIllegalArgumentException;
import org.hipparchus.optim.nonlinear.vector.constrained.SparseADMMQPOption;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Tests defaults, mutable settings and tolerance validation. */
class SparseADMMQPOptionTest {

    @Test
    void testDefaults() {
        final SparseADMMQPOption options = new SparseADMMQPOption();
        assertEquals(1.0e-9, SparseADMMQPOption.DEFAULT_EPS_ABS, 0.0);
        assertEquals(1.0e-12, SparseADMMQPOption.DEFAULT_EPS_REL, 0.0);
        assertEquals(SparseADMMQPOption.DEFAULT_EPS_ABS, options.getEpsAbs(), 0.0);
        assertEquals(SparseADMMQPOption.DEFAULT_EPS_REL, options.getEpsRel(), 0.0);
        assertTrue(options.isRefineIteration());
        assertEquals(10, options.getRefineMax());
        assertTrue(options.isPolish());
        assertEquals(3, options.getPolishMax());
        assertEquals(1.0e-6, options.getSigma(), 0.0);
        assertEquals(0.1, options.getRho(), 0.0);
        assertTrue(options.updateRho());
        assertEquals(500.0, options.getRhoUpdateFactor(), 0.0);
        assertFalse(options.isHotStart());
    }

    @Test
    void testIndependentTolerances() {
        final SparseADMMQPOption options = new SparseADMMQPOption();
        options.setEpsAbs(1.0e-6);
        assertEquals(SparseADMMQPOption.DEFAULT_EPS_REL, options.getEpsRel(), 0.0);
        options.setEpsRel(1.0e-3);
        assertEquals(1.0e-6, options.getEpsAbs(), 0.0);
        assertEquals(1.0e-3, options.getEpsRel(), 0.0);
        options.setEpsRel(0.0);
        assertEquals(1.0e-6, options.getEpsAbs(), 0.0);
        assertEquals(0.0, options.getEpsRel(), 0.0);
    }

    @Test
    void testPenaltyAndHotStartSettings() {
        final SparseADMMQPOption options = new SparseADMMQPOption();
        options.setHotStart(true);
        options.setUpdateRho(false);
        options.setRho(1.0);
        options.setSigma(1.0e-5);
        assertTrue(options.isHotStart());
        assertFalse(options.updateRho());
        assertEquals(1.0, options.getRho(), 0.0);
        assertEquals(1.0e-5, options.getSigma(), 0.0);
        assertEquals(500.0, options.getRhoUpdateFactor(), 0.0);
    }

    @Test
    void testIndependentCorrectionSettings() {
        final SparseADMMQPOption options = new SparseADMMQPOption();
        options.setRefineMax(5);
        options.setPolishMax(2);
        options.setRefineIteration(false);
        assertFalse(options.isRefineIteration());
        assertTrue(options.isPolish());
        options.setPolish(false);
        options.setRefineIteration(true);
        assertFalse(options.isPolish());
        assertTrue(options.isRefineIteration());
        assertEquals(2, options.getPolishMax());
        assertEquals(5, options.getRefineMax());
        options.setPolish(true);
        assertTrue(options.isPolish());
        assertEquals(2, options.getPolishMax());
    }

    @Test
    void testInvalidCorrectionSettings() {
        final SparseADMMQPOption options = new SparseADMMQPOption();
        for (final int count : new int[] {0, -1}) {
            assertThrows(MathIllegalArgumentException.class, () -> options.setRefineMax(count));
            assertThrows(MathIllegalArgumentException.class, () -> options.setPolishMax(count));
        }
        for (final double value : new double[] {0.0, -1.0, Double.NaN, Double.POSITIVE_INFINITY}) {
            assertThrows(MathIllegalArgumentException.class, () -> options.setRho(value));
            assertThrows(MathIllegalArgumentException.class, () -> options.setSigma(value));
        }
        assertThrows(MathIllegalArgumentException.class, () -> options.setRho(Double.MIN_VALUE));
    }

    @Test
    void testRhoUpdateFactor() {
        final SparseADMMQPOption options = new SparseADMMQPOption();
        assertEquals(SparseADMMQPOption.DEFAULT_RHO_UPDATE_FACTOR, options.getRhoUpdateFactor(), 0.0);
        options.setRhoUpdateFactor(10.0);
        assertEquals(10.0, options.getRhoUpdateFactor(), 0.0);
        assertThrows(MathIllegalArgumentException.class, () -> options.setRhoUpdateFactor(1.0));
        assertThrows(MathIllegalArgumentException.class, () -> options.setRhoUpdateFactor(0.0));
        assertThrows(MathIllegalArgumentException.class, () -> options.setRhoUpdateFactor(Double.NaN));
        assertThrows(MathIllegalArgumentException.class, () -> options.setRhoUpdateFactor(Double.POSITIVE_INFINITY));
    }

    @Test
    void testInvalidTolerance() {
        final SparseADMMQPOption options = new SparseADMMQPOption();
        assertThrows(MathIllegalArgumentException.class, () -> options.setEpsAbs(0.0));
        assertThrows(MathIllegalArgumentException.class, () -> options.setEpsAbs(-1.0));
        assertThrows(MathIllegalArgumentException.class, () -> options.setEpsRel(-1.0));
        for (final double invalid : new double[] {Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY}) {
            assertThrows(MathIllegalArgumentException.class, () -> options.setEpsAbs(invalid));
            assertThrows(MathIllegalArgumentException.class, () -> options.setEpsRel(invalid));
        }
    }
}
