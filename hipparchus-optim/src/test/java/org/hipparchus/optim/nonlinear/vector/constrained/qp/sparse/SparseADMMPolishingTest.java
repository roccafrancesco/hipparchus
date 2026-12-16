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

import org.hipparchus.linear.ArrayRealVector;
import org.hipparchus.linear.CompressedSparseColumnMatrix;
import org.hipparchus.linear.RealVector;
import org.hipparchus.optim.MaxIter;
import org.hipparchus.optim.SimpleBounds;
import org.hipparchus.optim.nonlinear.scalar.ObjectiveFunction;
import org.hipparchus.optim.nonlinear.vector.constrained.ADMMQPSolution;
import org.hipparchus.optim.nonlinear.vector.constrained.LagrangeSolution;
import org.hipparchus.optim.nonlinear.vector.constrained.LinearBoundedConstraint;
import org.hipparchus.optim.nonlinear.vector.constrained.LinearEqualityConstraint;
import org.hipparchus.optim.nonlinear.vector.constrained.LinearInequalityConstraint;
import org.hipparchus.optim.nonlinear.vector.constrained.QuadraticFunction;
import org.hipparchus.optim.nonlinear.vector.constrained.SparseADMMQPOption;
import org.hipparchus.optim.nonlinear.vector.constrained.SparseADMMQPSolver;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Focused functional checks for final polishing and the optimizer's existing contracts. */
class SparseADMMPolishingTest {

    /** Result with the public optimizer diagnostics retained for assertions. */
    private record Run(SparseADMMQPSolver solver, LagrangeSolution solution, ADMMQPSolution state) { }

    /** Construct a sparse diagonal matrix. */
    private static CompressedSparseColumnMatrix diagonal(final double... entries) {
        final CompressedSparseColumnMatrix matrix = new CompressedSparseColumnMatrix(entries.length, entries.length);
        for (int i = 0; i < entries.length; ++i) { matrix.setEntry(i, i, entries[i]); }
        return matrix;
    }

    /** Construct one coordinate constraint row. */
    private static CompressedSparseColumnMatrix row(final int dimension, final int coordinate) {
        final CompressedSparseColumnMatrix matrix = new CompressedSparseColumnMatrix(1, dimension);
        matrix.setEntry(0, coordinate, 1.0);
        return matrix;
    }

    /** Configure the same numerical tolerances for paired checks. */
    private static SparseADMMQPOption options(final boolean polishing) {
        final SparseADMMQPOption options = new SparseADMMQPOption();
        options.setEpsAbs(1.0e-9);
        options.setEpsRel(1.0e-9);
        options.setPolishing(polishing);
        return options;
    }

    /** Analytic HS21 problem, whose minimizer is x=(2,0). */
    private static PolishValidationData.Problem hs21() {
        final CompressedSparseColumnMatrix a = new CompressedSparseColumnMatrix(3, 2);
        a.setEntry(0, 0, 10.0);
        a.setEntry(1, 0, 1.0);
        a.setEntry(0, 1, -1.0);
        a.setEntry(2, 1, 1.0);
        return new PolishValidationData.Problem("HS21", diagonal(0.02, 2.0), a,
                new ArrayRealVector(2), new ArrayRealVector(new double[] {10.0, 2.0, -50.0}),
                new ArrayRealVector(new double[] {Double.POSITIVE_INFINITY, 50.0, 50.0}),
                -100.0, -99.96, 1.0e-5);
    }

    /** A scalar convex QP with a finite box. */
    private static PolishValidationData.Problem scalar(final double lower, final double upper) {
        return new PolishValidationData.Problem("SCALAR", diagonal(2.0), row(1, 0),
                new ArrayRealVector(1, -4.0), new ArrayRealVector(1, lower), new ArrayRealVector(1, upper),
                0.0, -4.0, 1.0e-9);
    }

    /** Run one bounded QP through the public optimizer API. */
    private static Run solve(final PolishValidationData.Problem problem, final boolean polishing, final int maxIter) {
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        final LagrangeSolution solution = solver.optimize(
                new ObjectiveFunction(new QuadraticFunction(problem.h(), problem.q(), problem.constant())),
                new LinearBoundedConstraint(problem.a(), problem.lower(), problem.upper()),
                new MaxIter(maxIter), options(polishing));
        return new Run(solver, solution,
                new ADMMQPSolution(solution.getX(), null, solution.getLambda(), solver.getLastProjectedPoint()));
    }

    /** Compare the entire returned iterate and the numerical operation counts. */
    private static void identical(final Run expected, final Run actual) {
        assertTrue(PolishValidationData.sameBits(expected.state().getX(), actual.state().getX()) &&
                PolishValidationData.sameBits(expected.state().getLambda(), actual.state().getLambda()) &&
                PolishValidationData.sameBits(expected.state().getZ(), actual.state().getZ()),
                "Returned primal-dual iterate changed");
        assertTrue(Double.doubleToRawLongBits(expected.solution().getValue()) ==
                Double.doubleToRawLongBits(actual.solution().getValue()), "Returned objective changed");
        assertTrue(expected.solver().getTerminationStatus() == actual.solver().getTerminationStatus() &&
                expected.solver().getIterations() == actual.solver().getIterations() &&
                expected.solver().getNumericFactors() == actual.solver().getNumericFactors() &&
                expected.solver().getLinearCorrections() == actual.solver().getLinearCorrections() &&
                expected.solver().getAcceptedCorrections() == actual.solver().getAcceptedCorrections() &&
                expected.solver().getFactorFailures() == actual.solver().getFactorFailures(),
                "Termination or numerical operation counts changed");
    }

    /** Verify that a converged call accepted its computed polishing candidate. */
    private static void acceptedPolish(final SparseADMMQPSolver baseline, final SparseADMMQPSolver polished) {
        assertTrue(baseline.isConverged() && polished.isConverged() &&
                baseline.getIterations() == polished.getIterations(), "Paired ADMM solves differ before polishing");
        assertTrue(polished.getNumericFactors() == baseline.getNumericFactors() + 1 &&
                polished.getLinearCorrections() == baseline.getLinearCorrections() + 4 &&
                polished.getAcceptedCorrections() == baseline.getAcceptedCorrections() + 1,
                "The fixture did not accept a computed polishing candidate");
    }

    /** No polishing work may run when the iteration budget ends before convergence. */
    @Test
    void testSkipPolishAtIterationLimit() {
        final Run before = solve(hs21(), false, 1);
        final Run enabled = solve(hs21(), true, 1);
        assertTrue(before.solver().getTerminationStatus() == SparseADMMQPSolver.TerminationStatus.MAX_ITERATIONS,
                "Functional gate case unexpectedly converged");
        identical(before, enabled);
    }

    /** Verify a strict original-residual improvement and unchanged ADMM iteration count. */
    @Test
    void testPolishReducesHS21Residuals() {
        final PolishValidationData.Problem problem = hs21();
        final Run before = solve(problem, false, 50000);
        final Run after = solve(problem, true, 50000);
        assertTrue(before.solver().isConverged() && after.solver().isConverged(), "Analytic QP did not converge");
        final PolishValidationData.Metrics baseline = PolishValidationData.measure(problem, before.state(), 1e-9, 1e-9);
        final PolishValidationData.Metrics polished = PolishValidationData.measure(problem, after.state(), 1e-9, 1e-9);
        assertTrue(polished.certified() && polished.primal() < baseline.primal() && polished.dual() < baseline.dual(),
                "Polishing did not improve both independently evaluated original residuals");
        assertTrue(before.solver().getIterations() == after.solver().getIterations(), "ADMM iteration count changed");
        assertTrue(after.solver().getNumericFactors() == before.solver().getNumericFactors() + 1 &&
                after.solver().getLinearCorrections() == before.solver().getLinearCorrections() + 4 &&
                after.solver().getAcceptedCorrections() == before.solver().getAcceptedCorrections() + 1,
                "Polishing operation counts are inconsistent");
        assertEquals(2.0, after.solution().getX().getEntry(0), 1e-13);
        assertEquals(0.0, after.solution().getX().getEntry(1), 1e-13);
        assertEquals(-0.04, after.solution().getLambda().getEntry(1), 1e-13);
        assertEquals(-99.96, after.solution().getValue(), 1e-12);
        assertEquals(after.state().getX().getEntry(0), after.solver().getLastProjectedPoint().getEntry(1), 1e-13);
    }

    /** Verify mixed multiplier signs, unrestricted equality signs and restored simple-bound rows. */
    @Test
    void testRestoreMultiplierSignsAfterPolish() {
        final double inf = Double.POSITIVE_INFINITY;
        final CompressedSparseColumnMatrix h = diagonal(2.0, 2.0, 2.0, 2.0);
        final RealVector q = new ArrayRealVector(new double[] {-4.0, 0.0, -6.0, 0.0});
        final LinearBoundedConstraint bounded = new LinearBoundedConstraint(row(4, 2),
                new ArrayRealVector(1, -inf), new ArrayRealVector(1, 1.0));
        final LinearInequalityConstraint inequality = new LinearInequalityConstraint(row(4, 1), new ArrayRealVector(1, 1.0));
        final ObjectiveFunction objective = new ObjectiveFunction(new QuadraticFunction(h, q, 0.0));
        final LinearEqualityConstraint equality = new LinearEqualityConstraint(row(4, 0), new ArrayRealVector(1, 1.0));
        final SimpleBounds bounds = new SimpleBounds(new double[] {-inf, -inf, -inf, 1.0}, new double[] {inf, inf, inf, inf});
        final SparseADMMQPSolver baseline = new SparseADMMQPSolver();
        baseline.optimize(bounded, inequality, objective, equality, bounds, options(false));
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        final LagrangeSolution result = solver.optimize(bounded, inequality, objective, equality, bounds, options(true));
        acceptedPolish(baseline, solver);
        final double[] expected = {-2.0, 2.0, 4.0, 0.0, 0.0, 0.0, -2.0};
        assertTrue(result.getLambda().getDimension() == expected.length, "Original multiplier rows were not restored");
        for (int i = 0; i < 4; ++i) { assertEquals(1.0, result.getX().getEntry(i), 1e-9); }
        for (int i = 0; i < expected.length; ++i) {
            assertEquals(expected[i], result.getLambda().getEntry(i), expected[i] == 0.0 ? 0.0 : 3e-9);
        }
        final RealVector signed = result.getLambda().copy();
        signed.setEntry(0, -signed.getEntry(0));
        signed.setEntry(1, -signed.getEntry(1));
        final CompressedSparseColumnMatrix a = new CompressedSparseColumnMatrix(7, 4);
        for (int i = 0; i < 3; ++i) { a.setEntry(i, i, 1.0); }
        for (int i = 0; i < 4; ++i) { a.setEntry(3 + i, i, 1.0); }
        final PolishValidationData.Problem problem = new PolishValidationData.Problem("MIXED", h, a, q,
                new ArrayRealVector(new double[] {1.0, 1.0, -inf, -inf, -inf, -inf, 1.0}),
                new ArrayRealVector(new double[] {1.0, inf, 1.0, inf, inf, inf, inf}), 0.0, -6.0, 1e-9);
        final PolishValidationData.Metrics metrics = PolishValidationData.measure(problem,
                new ADMMQPSolution(result.getX(), null, signed, solver.getLastProjectedPoint()), 1e-9, 1e-9);
        assertTrue(metrics.certified(), "Original stationarity or feasibility failed after multiplier conversion");
    }

    /** An interior solution has no active-set factorization; free rows keep zero multipliers. */
    @Test
    void testPreserveInactiveAndFreeRows() {
        final PolishValidationData.Problem interior = scalar(-10.0, 10.0);
        final Run disabled = solve(interior, false, 50000);
        final Run enabled = solve(interior, true, 50000);
        assertTrue(disabled.solver().isConverged(), "Interior QP did not converge");
        identical(disabled, enabled);
        final CompressedSparseColumnMatrix a = new CompressedSparseColumnMatrix(3, 1);
        a.setEntry(0, 0, 3.0);
        a.setEntry(1, 0, 1.0);
        a.setEntry(2, 0, -2.0);
        final double inf = Double.POSITIVE_INFINITY;
        final PolishValidationData.Problem mixed = new PolishValidationData.Problem("FREE_ROWS", diagonal(2.0), a,
                new ArrayRealVector(1, -4.0), new ArrayRealVector(new double[] {-inf, 0.0, -inf}),
                new ArrayRealVector(new double[] {inf, 1.0, inf}), 0.0, -3.0, 1e-9);
        final Run constrained = solve(mixed, true, 50000);
        assertTrue(constrained.solver().isConverged(), "QP with eliminated rows did not converge");
        assertEquals(0.0, constrained.solution().getLambda().getEntry(0), 0.0);
        assertEquals(2.0, constrained.solution().getLambda().getEntry(1), 3e-9);
        assertEquals(0.0, constrained.solution().getLambda().getEntry(2), 0.0);
        assertEquals(3.0 * constrained.solution().getX().getEntry(0), constrained.state().getZ().getEntry(0), 0.0);
        assertEquals(-2.0 * constrained.solution().getX().getEntry(0), constrained.state().getZ().getEntry(2), 0.0);
        assertTrue(PolishValidationData.measure(mixed, constrained.state(), 1e-9, 1e-9).certified(),
                "Restored rows fail independent KKT checks");
        final PolishValidationData.Problem allFree = new PolishValidationData.Problem("ALL_FREE", mixed.h(), a,
                mixed.q(), new ArrayRealVector(3, -inf), new ArrayRealVector(3, inf), 0.0, -4.0, 1e-9);
        final Run free = solve(allFree, true, 50000);
        assertTrue(free.solver().isConverged() && free.solver().getNumericFactors() == 1,
                "Completely free rows did not retain the unconstrained path");
        assertEquals(0.0, free.solution().getLambda().getLInfNorm(), 0.0);
    }

    /** Polishing uses its own correction budget even when ADMM refinement is disabled. */
    @Test
    void testIndependentPolishLimit() {
        final PolishValidationData.Problem problem = scalar(0.0, 1.0);
        final SparseADMMQPOption options = options(true);
        options.setRefineIteration(false);
        options.setGmresEnabled(true);
        final ObjectiveFunction objective = new ObjectiveFunction(new QuadraticFunction(problem.h(), problem.q(), 0.0));
        final LinearBoundedConstraint bounds = new LinearBoundedConstraint(problem.a(), problem.lower(), problem.upper());
        for (final int limit : new int[] {1, 2, 5}) {
            options.setPolishMax(limit);
            for (final boolean enabled : new boolean[] {false, true}) {
                options.setPolish(enabled);
                final SparseADMMQPSolver solver = new SparseADMMQPSolver();
                solver.optimize(objective, bounds, options);
                assertTrue(solver.isConverged());
                assertEquals(0, solver.getSecondCorrections());
                assertEquals(enabled ? 1 + limit : 0,
                             solver.getLinearCorrections());
            }
        }
    }

    /** Check retained factors, changed bounds and ownership after an accepted polished solution. */
    @Test
    void testReuseFactorsAfterPolishing() {
        final PolishValidationData.Problem problem = scalar(0.0, 1.0);
        final SparseADMMQPOption options = options(true);
        options.setHotStart(true);
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        final ObjectiveFunction objective = new ObjectiveFunction(new QuadraticFunction(problem.h(), problem.q(), 0.0));
        final LinearBoundedConstraint bounds = new LinearBoundedConstraint(problem.a(), problem.lower(), problem.upper());
        final SparseADMMQPOption baselineOptions = options(false);
        baselineOptions.setHotStart(true);
        final SparseADMMQPSolver baseline = new SparseADMMQPSolver();
        baseline.optimize(objective, bounds, baselineOptions);
        final LagrangeSolution first = solver.optimize(objective, bounds, options);
        acceptedPolish(baseline, solver);
        assertTrue(!solver.isFactorizationReused(), "First hot-start call has invalid state");
        first.getX().setEntry(0, Double.NaN);
        first.getLambda().setEntry(0, Double.NaN);
        solver.getLastProjectedPoint().setEntry(0, Double.NaN);
        final LagrangeSolution repeated = solver.optimize(objective, bounds, options);
        assertTrue(solver.isConverged() && solver.isFactorizationReused() && solver.getIterations() == 1 &&
                solver.getColdRestarts() == 0, "Retained factors or state were not reusable");
        assertEquals(1.0, repeated.getX().getEntry(0), 1e-9);
        assertEquals(2.0, repeated.getLambda().getEntry(0), 3e-9);
        final LagrangeSolution changed = solver.optimize(objective,
                new LinearBoundedConstraint(problem.a(), problem.lower(), new ArrayRealVector(1, 0.75)), options);
        assertTrue(solver.isConverged() && solver.isFactorizationReused() && solver.getColdRestarts() == 0,
                "Changed bounds invalidated otherwise reusable factors");
        assertEquals(0.75, changed.getX().getEntry(0), 1e-9);
        assertEquals(2.5, changed.getLambda().getEntry(0), 3e-9);
        final PolishValidationData.Problem updated = new PolishValidationData.Problem("HOT_UPDATED", problem.h(),
                problem.a(), problem.q(), problem.lower(), new ArrayRealVector(1, 0.75), 0.0, -2.4375, 1e-9);
        assertTrue(PolishValidationData.measure(updated,
                new ADMMQPSolution(changed.getX(), null, changed.getLambda(), solver.getLastProjectedPoint()),
                1e-9, 1e-9).certified(), "Hot-start result fails independent original KKT checks");
    }

}
