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

package org.hipparchus.optim.nonlinear.vector.constrained;

import org.hipparchus.linear.ArrayRealVector;
import org.hipparchus.linear.CompressedSparseColumnMatrix;
import org.hipparchus.linear.RealVector;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Tests of the package-private sparse ADMM matrix, KKT and polishing operations. */
public abstract class AbstractSparseADMMTest {

    /** Create the linear-system settings for a KKT test.
     * @param rho initial constraint penalty
     * @param relative relative tolerance
     * @param gmres whether to allow the second GMRES direction
     * @return configured options
     */
    private static SparseADMMQPOption kktOptions(final double rho, final double relative, final boolean gmres) {
        final SparseADMMQPOption options = new SparseADMMQPOption();
        options.setRho(rho);
        options.setEpsAbs(TOLERANCE);
        options.setEpsRel(relative);
        options.setGmresEnabled(gmres);
        return options;
    }

    /** Build a one-dimensional sparse operator. */
    private static CompressedSparseColumnMatrix scalarMatrix(final double value) {
        return CompressedSparseColumnMatrix.builder(1, 1).add(0, 0, value).build();
    }

    /** Absolute and relative tolerances used for the scaled problems. */
    protected static final double TOLERANCE = 1.0e-9;

    /** Create a positive definite Hessian with non-dyadic coefficients. */
    protected static CompressedSparseColumnMatrix hessian() {
        final CompressedSparseColumnMatrix h = new CompressedSparseColumnMatrix(2, 2);
        h.setEntry(0, 0, 1.3);
        h.setEntry(0, 1, 0.2);
        h.setEntry(1, 0, 0.2);
        h.setEntry(1, 1, 0.7);
        return h;
    }

    /** Create one linear constraint row. */
    protected static CompressedSparseColumnMatrix constraint() {
        final CompressedSparseColumnMatrix a = new CompressedSparseColumnMatrix(1, 2);
        a.setEntry(0, 0, 0.4);
        a.setEntry(0, 1, 1.1);
        return a;
    }

    /** Create the scaled linear objective. */
    protected static RealVector linear() {
        return new ArrayRealVector(new double[] {-1.0e9, 2.0e9});
    }

    /** Test row concatenation and row selection in compressed sparse column form. */
    @Test
    protected void testStackAndSelectRows() {
        final CompressedSparseColumnMatrix first = CompressedSparseColumnMatrix.builder(2, 2)
                .add(0, 0, 2.0).add(1, 1, 3.0).build();
        final CompressedSparseColumnMatrix second = CompressedSparseColumnMatrix.builder(1, 2)
                .add(0, 0, 4.0).add(0, 1, 5.0).build();
        final CompressedSparseColumnMatrix stacked = ADMMQPMatrices.stack(2, first, second);
        assertEquals(3, stacked.getRowDimension());
        assertEquals(2, stacked.getColumnDimension());
        assertEquals(2.0, stacked.getEntry(0, 0), 1.0e-14);
        assertEquals(3.0, stacked.getEntry(1, 1), 1.0e-14);
        assertEquals(4.0, stacked.getEntry(2, 0), 1.0e-14);
        assertEquals(5.0, stacked.getEntry(2, 1), 1.0e-14);
        final CompressedSparseColumnMatrix retained = ADMMQPMatrices.selectRows(stacked,
                new int[] {0, -1, 1}, 2);
        assertEquals(2.0, retained.getEntry(0, 0), 1.0e-14);
        assertEquals(0.0, retained.getEntry(0, 1), 1.0e-14);
        assertEquals(4.0, retained.getEntry(1, 0), 1.0e-14);
        assertEquals(5.0, retained.getEntry(1, 1), 1.0e-14);
    }

    /** Test the analytically known upper-triangular KKT coefficients. */
    @Test
    protected void testKktAssembly() {
        final CompressedSparseColumnMatrix h = CompressedSparseColumnMatrix.builder(2, 2)
                .add(0, 0, 2.0).add(0, 1, 0.5).add(1, 0, 0.5).build();
        final CompressedSparseColumnMatrix a = CompressedSparseColumnMatrix.builder(1, 2)
                .add(0, 0, 1.0).add(0, 1, -2.0).build();
        final CompressedSparseColumnMatrix kkt = ADMMQPMatrices.kkt(h, a.transpose(),
                0.25, new ArrayRealVector(new double[] {-4.0}));
        assertEquals(3, kkt.getRowDimension());
        assertEquals(3, kkt.getColumnDimension());
        assertEquals(2.25, kkt.getEntry(0, 0), 1.0e-14);
        assertEquals(0.5, kkt.getEntry(0, 1), 1.0e-14);
        assertEquals(0.25, kkt.getEntry(1, 1), 1.0e-14);
        assertEquals(1.0, kkt.getEntry(0, 2), 1.0e-14);
        assertEquals(-2.0, kkt.getEntry(1, 2), 1.0e-14);
        assertEquals(-4.0, kkt.getEntry(2, 2), 1.0e-14);
        assertEquals(0.0, kkt.getEntry(2, 0), 1.0e-14);
    }

    /** Test an unconstrained proximal update against its analytic solution. */
    @Test
    protected void testUnconstrainedStep() {
        final CompressedSparseColumnMatrix h = scalarMatrix(2.0);
        final ADMMQPSparseKKT kkt = new ADMMQPSparseKKT(h, null,
                new ArrayRealVector(new double[] {-2.0}), new ArrayRealVector(0),
                new ArrayRealVector(0), kktOptions(1.0, TOLERANCE, false), 0);
        final RealVector next = kkt.iterateUnconstrained(new ArrayRealVector(new double[] {0.0}));
        assertEquals(2.0 / (2.0 + 1.0e-6), next.getEntry(0), 1.0e-10);
        assertEquals(1, kkt.getNumericFactors());
    }

    /** Test bound projection and numerical refactorization after a penalty change. */
    @Test
    protected void testBoundedStepAndPenaltyChange() {
        final CompressedSparseColumnMatrix h = scalarMatrix(2.0);
        final CompressedSparseColumnMatrix a = scalarMatrix(1.0);
        final RealVector lower = new ArrayRealVector(new double[] {0.0});
        final RealVector upper = new ArrayRealVector(new double[] {2.0});
        final ADMMQPSparseKKT kkt = new ADMMQPSparseKKT(h, a,
                new ArrayRealVector(new double[] {-2.0}), lower, upper,
                kktOptions(1.0, TOLERANCE, false), 0);
        assertTrue(kkt.matches(h, a), "Unchanged input not recognized");
        final RealVector zero = new ArrayRealVector(new double[] {0.0});
        final ADMMQPSolution point = kkt.iterate(zero, zero, zero);
        assertEquals(1, point.getX().getDimension());
        assertEquals(1, point.getZ().getDimension());
        assertTrue(point.getZ().getEntry(0) >= 0.0 && point.getZ().getEntry(0) <= 2.0);
        assertTrue(kkt.updateIndividualPenalties(1.0e8, SparseADMMQPOption.DEFAULT_RHO_UPDATE_FACTOR));
        assertEquals(2, kkt.getNumericFactors());
        final ADMMQPSolution updated = kkt.iterate(point.getX(), point.getLambda(), point.getZ());
        assertTrue(Double.isFinite(updated.getX().getEntry(0)), "Non-finite iterate");
    }

    /** Test that no active box faces preserves the original state. */
    @Test
    protected void testPolishLeavesInteriorPointUnchanged() {
        final CompressedSparseColumnMatrix unit = scalarMatrix(1.0);
        final ADMMQPSolution state = new ADMMQPSolution(new ArrayRealVector(new double[] {0.0}), null,
                new ArrayRealVector(new double[] {0.0}), new ArrayRealVector(new double[] {0.0}));
        final SparseADMMFinalPolish.Result result = SparseADMMFinalPolish.polish(unit, unit,
                new ArrayRealVector(new double[] {0.0}), new ArrayRealVector(new double[] {-1.0}),
                new ArrayRealVector(new double[] {1.0}), state, 1.0e-8, 1.0e-8, 3);
        assertFalse(result.accepted());
        assertSame(state, result.state());
        assertEquals(0, result.numericFactors());
    }
    /** Project the previous point with the individual penalty from the previous solve. */
    @Test
    protected void testProjectionUsesUpdatedPenalty() {
        final CompressedSparseColumnMatrix h = scalarMatrix(2.0);
        final CompressedSparseColumnMatrix a = scalarMatrix(1.0);
        final RealVector q = new ArrayRealVector(1, -4.0);
        final ArrayRealVector zero = new ArrayRealVector(1);
        final ArrayRealVector one = new ArrayRealVector(1, 1.0);
        final ADMMQPSparseKKT kkt = new ADMMQPSparseKKT(h, a, q, zero, one,
                                                        kktOptions(0.1, 0.0, true), 0);
        kkt.iterate(zero, zero, zero);
        kkt.updateIndividualPenalties(1.0e8, SparseADMMQPOption.DEFAULT_RHO_UPDATE_FACTOR);
        kkt.updateProblem(h, a, q, zero, new ArrayRealVector(1, 4.0),
                          kktOptions(0.1, 0.0, true));
        // With the active penalty at 50, the new box contains 1 + 2 / 50.
        final double z = kkt.projectStart(one, new ArrayRealVector(1, 2.0)).getEntry(0);
        assertEquals(1.04, z, 1.0e-14);
        assertEquals(0, kkt.getNumericFactors());
    }

    /** Check the absolute floor for a zero right-hand side in both KKT paths. */
    @Test
    protected void testZeroRightHandSideNeedsNoCorrection() {
        for (final boolean constrained : new boolean[] {false, true}) {
            final RealVector zero = new ArrayRealVector(2);
            final RealVector bound = new ArrayRealVector(constrained ? 1 : 0);
            final ADMMQPSparseKKT kkt = new ADMMQPSparseKKT(hessian(),
                    constrained ? constraint() : null, zero, bound, bound,
                    kktOptions(0.1, TOLERANCE, true), 0);
            final RealVector x = constrained ? kkt.iterate(zero, bound, bound).getX() :
                                              kkt.iterateUnconstrained(zero);
            assertTrue(x.getLInfNorm() == 0.0 && kkt.getLinearError() == 0.0,
                    "A zero right-hand side must yield a finite zero solution and residual");
            assertTrue(kkt.getLinearCorrections() == 0, "An exact zero solution requires no correction");
        }
    }

    /** Check that changing tolerance in either direction takes effect without refactorization. */
    @Test
    protected void testToleranceChangePreservesFactors() {
        final CompressedSparseColumnMatrix h = hessian();
        final CompressedSparseColumnMatrix a = constraint();
        final RealVector q = linear();
        final RealVector bound = new ArrayRealVector(1, 1.0e9);
        final RealVector x = new ArrayRealVector(2);
        final RealVector zero = new ArrayRealVector(1);
        final ADMMQPSparseKKT kkt = new ADMMQPSparseKKT(h, a, q, bound, bound,
                                                       kktOptions(0.1, 0.0, true), 0);
        kkt.iterate(x, zero, zero);
        assertTrue(kkt.getLinearCorrections() > 0, "Absolute correction was not exercised");
        for (final double relative : new double[] {TOLERANCE, 0.0}) {
            kkt.updateProblem(h, a, q, bound, bound, kktOptions(0.1, relative, true));
            kkt.iterate(x, zero, zero);
            assertTrue((kkt.getLinearCorrections() == 0) == (relative > 0.0),
                    "Updated relative tolerance was not applied");
            assertTrue(kkt.getNumericFactors() == 0 && kkt.getFactorFailures() == 0,
                    "A tolerance change must preserve the existing factors");
        }
    }

    /** Reject an inconsistent active-side guess while preserving a certified input state. */
    @Test
    protected void testRejectInconsistentActiveSetWithoutChangingState() {
        final CompressedSparseColumnMatrix a = new CompressedSparseColumnMatrix(2, 1);
        a.setEntry(0, 0, 1.0);
        a.setEntry(1, 0, 1.0);
        final RealVector lower = new ArrayRealVector(new double[] {1.0, Double.NEGATIVE_INFINITY});
        final RealVector upper = new ArrayRealVector(new double[] {Double.POSITIVE_INFINITY, 1.0 + 1e-12});
        final ADMMQPSolution state = new ADMMQPSolution(new ArrayRealVector(1, 1.0), null,
                new ArrayRealVector(new double[] {-2.0, 1e-10}), new ArrayRealVector(2, 1.0));
        final RealVector x = state.getX().copy();
        final RealVector y = state.getLambda().copy();
        final RealVector z = state.getZ().copy();
        // At x = 1 both rows are feasible and stationarity is satisfied to 1e-9.
        assertEquals(0.0, a.operate(x).subtract(z).getLInfNorm(), 0.0);
        assertTrue(z.getEntry(0) >= lower.getEntry(0) && z.getEntry(1) <= upper.getEntry(1));
        assertEquals(0.0, 2.0 * x.getEntry(0) + y.getEntry(0) + y.getEntry(1), 1e-9);
        final SparseADMMFinalPolish.Result result = SparseADMMFinalPolish.polish(
                scalarMatrix(2.0), a, new ArrayRealVector(1), lower, upper, state, 1e-9, 0.0, 3);
        assertFalse(result.accepted());
        assertSame(state, result.state());
        assertEquals(1, result.numericFactors());
        assertEquals(4, result.linearSolves());
        assertEquals(0, result.factorFailures());
        assertArrayEquals(x.toArray(), state.getX().toArray());
        assertArrayEquals(y.toArray(), state.getLambda().toArray());
        assertArrayEquals(z.toArray(), state.getZ().toArray());
    }
}
