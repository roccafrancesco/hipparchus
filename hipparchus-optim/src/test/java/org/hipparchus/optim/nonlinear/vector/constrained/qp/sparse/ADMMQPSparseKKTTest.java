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
