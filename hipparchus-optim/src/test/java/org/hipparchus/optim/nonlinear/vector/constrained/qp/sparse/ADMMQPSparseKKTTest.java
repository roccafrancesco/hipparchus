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

import org.hipparchus.dfp.Dfp;
import org.hipparchus.dfp.DfpField;
import org.hipparchus.linear.ArrayRealVector;
import org.hipparchus.linear.CompressedSparseColumnMatrix;
import org.hipparchus.linear.RealVector;
import org.hipparchus.optim.MaxIter;
import org.hipparchus.optim.nonlinear.scalar.ObjectiveFunction;
import org.hipparchus.optim.nonlinear.vector.constrained.AbstractSparseADMMTest;
import org.hipparchus.optim.nonlinear.vector.constrained.LagrangeSolution;
import org.hipparchus.optim.nonlinear.vector.constrained.LinearBoundedConstraint;
import org.hipparchus.optim.nonlinear.vector.constrained.QuadraticFunction;
import org.hipparchus.optim.nonlinear.vector.constrained.SparseADMMQPOption;
import org.hipparchus.optim.nonlinear.vector.constrained.SparseADMMQPSolver;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Tests sparse KKT solves and the effect of relative tolerances on convergence. */
class ADMMQPSparseKKTTest extends AbstractSparseADMMTest {

    /** Solve the same quadratic objective with optional equality rows in box form. */
    private static LagrangeSolution solve(final SparseADMMQPSolver solver,
                                          final CompressedSparseColumnMatrix h,
                                          final CompressedSparseColumnMatrix a,
                                          final RealVector q, final RealVector bound,
                                          final SparseADMMQPOption options, final int iterations) {
        final ObjectiveFunction objective = new ObjectiveFunction(new QuadraticFunction(h, q, 0.0));
        if (a == null) {
            return solver.optimize(objective, options, new MaxIter(iterations));
        }
        return solver.optimize(objective, new LinearBoundedConstraint(a, bound, bound),
                               options, new MaxIter(iterations));
    }

    /** The nearest double to 1/3 has residual 2^-54 for the scalar equation 3x = 1. */
    @Test
    void testRefinementThresholdAndStagnation() {
        final CompressedSparseColumnMatrix h = CompressedSparseColumnMatrix.builder(1, 1)
                .add(0, 0, 2.0).build();
        final RealVector q = new ArrayRealVector(1, -1.0);
        final SparseADMMQPOption options = new SparseADMMQPOption();
        options.setSigma(1.0);
        options.setEpsRel(0.0);
        final double error = Math.scalb(1.0, -54);
        for (final int attempts : new int[] {0, 1}) {
            // At equality no solve is needed. Below it the trial rounds back to the same point.
            options.setEpsAbs((attempts == 0 ? 10.0 : 5.0) * error);
            final SparseADMMQPSolver solver = new SparseADMMQPSolver();
            final LagrangeSolution result = solve(solver, h, null, q, null, options, 1);
            assertEquals(1.0 / 3.0, result.getX().getEntry(0), 0.0);
            assertEquals(error, solver.getLinearResidual(), 0.0);
            assertEquals(attempts, solver.getLinearCorrections());
            assertEquals(0, solver.getAcceptedCorrections());
            assertEquals(0, solver.getSecondCorrections());
        }
    }

    /** A correction that increases the residual must leave the direct solution intact. */
    @Test
    void testRejectGrowingLinearResidual() {
        final double ulp = Math.ulp(1.0);
        final CompressedSparseColumnMatrix h = CompressedSparseColumnMatrix.builder(2, 2)
                .add(0, 0, 1.0).add(0, 1, 1.0).add(1, 0, 1.0).add(1, 1, 1.0 + 4.0 * ulp).build();
        final RealVector q = new ArrayRealVector(new double[] {-1.0, 1.0});
        final SparseADMMQPOption options = new SparseADMMQPOption();
        options.setSigma(1.5 * ulp);
        options.setEpsRel(0.0);
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        options.setEpsAbs(10.0);
        final RealVector direct = solve(solver, h, null, q, null, options, 1).getX();
        final double error = solver.getLinearResidual();
        assertEquals(0, solver.getLinearCorrections());

        // The first trial increases the infinity norm from about 1/8 to 13/64.
        options.setEpsAbs(TOLERANCE);
        final RealVector retained = solve(solver, h, null, q, null, options, 1).getX();
        assertEquals(1, solver.getLinearCorrections());
        assertEquals(0, solver.getAcceptedCorrections());
        assertEquals(error, solver.getLinearResidual(), 0.0);
        assertArrayEquals(direct.toArray(), retained.toArray());
    }

    /** Exercise the correction limit with a nearly singular positive definite Hessian. */
    @Test
    void testRefinementLimitReusesFactors() {
        final double ulp = Math.ulp(1.0);
        final CompressedSparseColumnMatrix h = CompressedSparseColumnMatrix.builder(2, 2)
                .add(0, 0, 1.0).add(0, 1, 1.0).add(1, 0, 1.0).add(1, 1, 1.0 + 2.0 * ulp).build();
        final RealVector q = new ArrayRealVector(new double[] {-1.0, 1.0});
        final SparseADMMQPOption options = new SparseADMMQPOption();
        // The shifted diagonal rounds up by a quarter ulp in the factored matrix.
        options.setSigma(0.75 * ulp);
        options.setEpsRel(0.0);
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        for (final int limit : new int[] {1, 3, 5, 10}) {
            options.setRefineMax(limit);
            solve(solver, h, null, q, null, options, 1);
            assertEquals(limit, solver.getLinearCorrections());
            assertEquals(limit, solver.getAcceptedCorrections());
            assertEquals(0, solver.getSecondCorrections());
            assertEquals(1, solver.getNumericFactors());
            assertTrue(solver.getLinearResidual() > 0.1 * options.getEpsAbs());
        }
        options.setGmresEnabled(true);
        options.setRefineMax(1);
        solve(solver, h, null, q, null, options, 1);
        assertEquals(1, solver.getLinearCorrections());
        assertEquals(0, solver.getSecondCorrections());
        options.setRefineIteration(false);
        options.setRefineMax(10);
        solve(solver, h, null, q, null, options, 1);
        assertEquals(0, solver.getLinearCorrections());
        assertEquals(0, solver.getSecondCorrections());
        assertTrue(solver.getLinearResidual() > 0.1 * options.getEpsAbs());
    }

    /** The first step from zero solves (H + sigma I + rho A' A) x = -q. */
    @Test
    void testUniformInitialPenalty() {
        final CompressedSparseColumnMatrix h = CompressedSparseColumnMatrix.builder(1, 1)
                .add(0, 0, 2.0).build();
        final CompressedSparseColumnMatrix a = CompressedSparseColumnMatrix.builder(2, 1)
                .add(0, 0, 1.0).add(1, 0, 2.0).build();
        final SparseADMMQPOption options = new SparseADMMQPOption();
        options.setUpdateRho(false);
        options.setPolish(false);
        for (final double rho : new double[] {0.1, 1.0}) {
            options.setRho(rho);
            final SparseADMMQPSolver solver = new SparseADMMQPSolver();
            final LagrangeSolution sol = solve(solver, h, a, new ArrayRealVector(1, -4.0),
                                                new ArrayRealVector(2), options, 1);
            final double expected = 4.0 / (2.0 + options.getSigma() + 5.0 * rho);
            assertEquals(expected, sol.getX().getEntry(0), 4.0 * Math.ulp(expected));
            assertEquals(0, solver.getPenaltyUpdates());
        }
    }

    /** Check that both public optimization paths forward the relative tolerance to the KKT solver. */
    @Test
    void testRelativeToleranceControlsLinearCorrection() {
        for (final boolean constrained : new boolean[] {false, true}) {
            final CompressedSparseColumnMatrix h = hessian();
            final CompressedSparseColumnMatrix a = constrained ? constraint() : null;
            final RealVector bound = new ArrayRealVector(constrained ? 1 : 0, 1.0e9);
            for (final double relative : new double[] {0.0, TOLERANCE}) {
                final SparseADMMQPOption options = new SparseADMMQPOption();
                options.setEpsAbs(TOLERANCE);
                options.setEpsRel(relative);
                final SparseADMMQPSolver solver = new SparseADMMQPSolver();
                solve(solver, h, a, linear(), bound, options, 1);
                assertTrue(solver.getIterations() == 1, "Expected one ADMM iteration");
                if (relative == 0.0) {
                    assertTrue(solver.getLinearCorrections() > 0,
                            "Absolute accuracy must request a correction on the scaled system");
                } else {
                    assertTrue(solver.getLinearCorrections() == 0,
                            "The direct solution already satisfies the requested relative accuracy");
                    assertTrue(solver.getLinearResidual() > 0.1 * TOLERANCE,
                            "The reported linear residual must remain absolute");
                }
            }
        }
    }

    /** Certify primal and dual QP residuals using independent 50-digit arithmetic. */
    private static void certify(final CompressedSparseColumnMatrix h,
                                final CompressedSparseColumnMatrix a,
                                final RealVector q, final RealVector bound,
                                final LagrangeSolution solution, final double relative) {
        final DfpField field = new DfpField(50);
        double dual = 0.0;
        double hNorm = 0.0;
        double atNorm = 0.0;
        for (int i = 0; i < q.getDimension(); ++i) {
            Dfp hx = field.getZero();
            Dfp aty = field.getZero();
            for (int j = 0; j < q.getDimension(); ++j) {
                hx = hx.add(field.newDfp(h.getEntry(i, j)).multiply(
                        field.newDfp(solution.getX().getEntry(j))));
            }
            if (a != null) {
                for (int j = 0; j < a.getRowDimension(); ++j) {
                    aty = aty.add(field.newDfp(a.getEntry(j, i)).multiply(
                            field.newDfp(solution.getLambda().getEntry(j))));
                }
            }
            hNorm = Math.max(hNorm, hx.abs().toDouble());
            atNorm = Math.max(atNorm, aty.abs().toDouble());
            dual = Math.max(dual, hx.add(field.newDfp(q.getEntry(i))).add(aty).abs().toDouble());
        }
        assertTrue(dual <= TOLERANCE + relative * Math.max(hNorm, Math.max(atNorm, q.getLInfNorm())),
                "Independent stationarity certificate failed: " + dual);
        if (a != null) {
            double primal = 0.0;
            double axNorm = 0.0;
            for (int i = 0; i < a.getRowDimension(); ++i) {
                Dfp ax = field.getZero();
                for (int j = 0; j < q.getDimension(); ++j) {
                    ax = ax.add(field.newDfp(a.getEntry(i, j)).multiply(
                            field.newDfp(solution.getX().getEntry(j))));
                }
                axNorm = Math.max(axNorm, ax.abs().toDouble());
                primal = Math.max(primal, ax.subtract(field.newDfp(bound.getEntry(i))).abs().toDouble());
            }
            assertTrue(primal <= TOLERANCE + relative * Math.max(axNorm, bound.getLInfNorm()),
                    "Independent feasibility certificate failed: " + primal);
        }
    }

    /** Check certified relative convergence and changed tolerance on a public hot start. */
    @Test
    void testHotStartUsesNewRelativeTolerance() {
        for (final boolean constrained : new boolean[] {false, true}) {
            final CompressedSparseColumnMatrix h = hessian();
            final CompressedSparseColumnMatrix a = constrained ? constraint() : null;
            final RealVector q = linear();
            final RealVector bound = new ArrayRealVector(constrained ? 1 : 0, 1.0e9);
            final SparseADMMQPOption options = new SparseADMMQPOption();
            options.setEpsAbs(TOLERANCE);
            options.setEpsRel(TOLERANCE);
            options.setHotStart(true);
            options.setPolishing(false);
            final SparseADMMQPSolver solver = new SparseADMMQPSolver();
            LagrangeSolution solution = solve(solver, h, a, q, bound, options, 50000);
            assertTrue(solver.isConverged(), "Scaled QP did not converge: " + solver.getTerminationStatus());
            certify(h, a, q, bound, solution, TOLERANCE);
            if (constrained) {
                options.setEpsRel(1.0e-12);
                solution = solve(solver, h, a, q, bound, options, 50000);
                assertTrue(solver.isConverged() && solver.isFactorizationReused() &&
                        solver.getNumericFactors() == 0, "Relative hot start must retain its factors");
                certify(h, a, q, bound, solution, 1.0e-12);
                options.setEpsRel(0.0);
                solve(solver, h, a, q, bound, options, 1);
                assertTrue(solver.isFactorizationReused() && solver.getNumericFactors() == 0 &&
                        solver.getLinearCorrections() > 0,
                        "A public hot start must forward the changed KKT tolerance");
            }
        }
    }
}
