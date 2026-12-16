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

import org.hipparchus.exception.LocalizedCoreFormats;
import org.hipparchus.exception.MathIllegalArgumentException;
import org.hipparchus.linear.ArrayRealVector;
import org.hipparchus.linear.RealMatrix;
import org.hipparchus.linear.RealVector;
import org.hipparchus.optim.ConvergenceChecker;
import org.hipparchus.optim.MaxIter;
import org.hipparchus.optim.OptimizationData;
import org.hipparchus.optim.nonlinear.scalar.GoalType;
import org.hipparchus.optim.nonlinear.scalar.ObjectiveFunction;
import org.hipparchus.util.MathUtils;

/**
 * Sparse ADMM optimizer for convex quadratic programs with linear constraints.
 * <p>Uses individual penalty updates as in Verheijen, Goswami and Lazar,
 * <a href="https://arxiv.org/abs/2506.11608">SuperADMM (2025)</a>, and an
 * AMD-ordered sparse LDL factorization of the regularized KKT system.</p>
 * <p>The solver reads the {@link RealMatrix} and {@link RealVector} data of the
 * objective and linear constraints directly. Only the KKT system requires
 * compressed sparse column storage. Keep the inputs unchanged during a solve.</p>
 * <p>Constraints are optional. If a constraint type occurs more than once,
 * its last block is used. Convergence requires both primal and dual residual
 * tolerances. Polishing and hot starts are configured through
 * {@link SparseADMMQPOption}.</p>
 * <p>Use {@link MaxIter} for the iteration limit (default 50000) and
 * {@link #getTerminationStatus()} to interpret the returned point.
 * The optimizer is not thread-safe.</p>
 * @since 5.1
 */
public class SparseADMMQPSolver extends QPOptimizer {

    /** Default number of ADMM iterations, excluding linear corrections. */
    public static final int DEFAULT_MAX_ITERATIONS = 50000;

    /** Initial upper bound on the individual penalties. */
    private static final double INITIAL_BOUND = 1.0e8;

    /** Reduction factor of the penalty bound on numerical difficulty. */
    private static final double BOUND_REDUCTION = 0.5;

    /** Termination reason of the last optimization. */
    public enum TerminationStatus {
        /** No optimization has been performed. */
        NOT_STARTED,
        /** Both original QP residuals satisfy their tolerances. */
        SOLVED,
        /** The ADMM iteration limit was reached. */
        MAX_ITERATIONS,
        /** The numerical penalty bound fell below one. */
        PENALTY_LIMIT,
        /** A KKT factorization failed. */
        FACTORIZATION_FAILED,
        /** The computation produced a non-finite value. */
        NUMERICAL_FAILURE
    }

    /**
     * Data of one effective constrained problem: minimize 1/2 x'Hx + q'x subject to l &le; Ax &le; u.
     * @param h symmetric Hessian
     * @param a effective constraint matrix
     * @param q linear objective coefficient
     * @param lower lower constraint bounds
     * @param upper upper constraint bounds
     */
    private record Problem(RealMatrix h, ADMMQPMatrices.Constraints a,
                           RealVector q, RealVector lower, RealVector upper) { }

    /**
     * Constraint blocks in the Hipparchus row order: equalities, lower inequalities,
     * bounded rows, variable bounds.
     * @param matrices coefficient matrices of the linear blocks, excluding implicit variable bounds
     * @param lowers lower bounds of each block
     * @param uppers upper bounds of each block
     * @param signChangeCount number of leading rows (equalities and lower inequalities)
     *                        whose multipliers are negated on return
     */
    private record Blocks(RealMatrix[] matrices, RealVector[] lowers, RealVector[] uppers,
                          int signChangeCount) {

        /** Store a linear constraint after checking its dimensions.
         * @param index block index
         * @param constraint constraint supplying both bounds
         * @param matrix constraint coefficients
         * @param n number of variables
         */
        private void set(final int index, final Constraint constraint, final RealMatrix matrix, final int n) {
            MathUtils.checkDimension(matrix.getColumnDimension(), n);
            final RealVector lower = constraint.getLowerBound();
            MathUtils.checkDimension(matrix.getRowDimension(), lower.getDimension());
            validateFinite(matrix);
            matrices[index] = matrix;
            lowers[index] = lower;
            uppers[index] = constraint.getUpperBound();
        }
    }

    /**
     * Starting point for the next constrained solve.
     * @param x primal point
     * @param y signed ADMM multipliers in the original constraint order
     */
    private record HotStart(RealVector x, RealVector y) { }

    /** Counters and residuals of the last optimization. */
    private static final class Diagnostics {
        /** Original-coordinate primal residual norm. */
        private double primalResidual = Double.NaN;
        /** Original-coordinate dual residual norm. */
        private double dualResidual = Double.NaN;
        /** Compensated ADMM linear-system residual norm. */
        private double linearResidual = Double.NaN;
        /** Successful numeric factorizations. */
        private int numericFactors;
        /** Attempted auxiliary triangular solves. */
        private int linearCorrections;
        /** Accepted iterative and final polishing correction candidates. */
        private int acceptedCorrections;
        /** Failed numeric factorizations. */
        private int factorFailures;
        /** Successful individual penalty updates. */
        private int penaltyUpdates;
    }

    /** Configuration supplied as optimization data. */
    private SparseADMMQPOption settings = new SparseADMMQPOption();

    /** Quadratic objective. */
    private QuadraticFunction function;

    /** Equality constraint block (may be null). */
    private LinearEqualityConstraint eqConstraint;

    /** Lower-bounded inequality constraint block (may be null). */
    private LinearInequalityConstraint iqConstraint;

    /** General two-sided constraint block (may be null). */
    private LinearBoundedConstraint bqConstraint;

    /** Last termination reason. */
    private TerminationStatus status = TerminationStatus.NOT_STARTED;

    /** Last projected constraint iterate, in stacked row order. */
    private RealVector lastZ;

    /** Diagnostics of the last optimization. */
    private Diagnostics stats = new Diagnostics();

    /** State available for the next compatible solve. */
    private HotStart hotStart;

    /** Construct an optimizer with the default settings. */
    public SparseADMMQPSolver() {
        iterations = iterations.withMaximalCount(DEFAULT_MAX_ITERATIONS);
    }

    /** {@inheritDoc} */
    @Override
    protected void parseOptimizationData(final OptimizationData... optData) {
        super.parseOptimizationData(optData);
        // A new objective or constraint replaces the stored constraint blocks.
        // Calls supplying only options or an initial guess retain the parsed problem.
        for (final OptimizationData data : optData) {
            if (data instanceof ObjectiveFunction || data instanceof Constraint) {
                eqConstraint = null;
                iqConstraint = null;
                bqConstraint = null;
                break;
            }
        }
        for (final OptimizationData data : optData) {
            if (data instanceof ObjectiveFunction objective) {
                if (!(objective.getObjectiveFunction() instanceof QuadraticFunction quadratic)) {
                    throw invalid("SuperADMM requires a quadratic objective");
                }
                function = quadratic;
            } else if (data instanceof LinearEqualityConstraint equality) {
                eqConstraint = equality;
            } else if (data instanceof LinearInequalityConstraint inequality) {
                iqConstraint = inequality;
            } else if (data instanceof LinearBoundedConstraint constraint) {
                bqConstraint = constraint;
            } else if (data instanceof SparseADMMQPOption option) {
                settings = option;
            } else if (data instanceof Constraint) {
                throw invalid("SuperADMM supports only linear constraints");
            } else if (data == GoalType.MAXIMIZE) {
                throw invalid("SuperADMM minimizes a convex quadratic objective");
            } else if (data instanceof MatrixDecompositionTolerance) {
                throw invalid("A separate decomposition tolerance is not supported by the sparse LDL kernel");
            }
        }
    }

    /** {@inheritDoc} */
    @Override
    public LagrangeSolution doOptimize() {
        resetDiagnostics();
        if (function == null) {
            throw invalid("Missing quadratic objective");
        }

        final int n = function.dim();
        final RealMatrix h = function.getP();
        final RealVector q = function.getQ();
        MathUtils.checkDimension(h.getColumnDimension(), n);
        validateHessian(h);
        validateFinite(q);
        if (!Double.isFinite(function.getD())) {
            throw invalid("Non-finite objective constant");
        }

        final Blocks blocks = collectBlocks(n);
        final double[] start = getStartPoint();
        final RealVector initialX = start == null ? new ArrayRealVector(n) : new ArrayRealVector(start, false);
        MathUtils.checkDimension(initialX.getDimension(), n);
        validateFinite(initialX);
        if (blocks.lowers().length == 0) {
            return solveUnconstrained(h, q, initialX);
        }

        return solveWithEffectiveConstraints(h, q, blocks, initialX);
    }

    /**
     * Gather the configured constraints in the established Hipparchus row order.
     * Equality and inequality multipliers are negated on return, while bounded
     * rows keep the signed ADMM multiplier convention.
     * @param n number of variables
     * @return constraint blocks (empty arrays if there are no constraints)
     */
    private Blocks collectBlocks(final int n) {
        final double[] lowerBounds = getLowerBound();
        final double[] upperBounds = getUpperBound();
        final boolean hasBounds = lowerBounds != null || upperBounds != null;
        final int linearBlocks = (eqConstraint == null ? 0 : 1) +
                                 (iqConstraint == null ? 0 : 1) +
                                 (bqConstraint == null ? 0 : 1);
        final int blockCount = linearBlocks + (hasBounds ? 1 : 0);
        final int signChangeCount = Math.addExact(eqConstraint == null ? 0 : eqConstraint.dimY(),
                                                  iqConstraint == null ? 0 : iqConstraint.dimY());
        final Blocks blocks = new Blocks(new RealMatrix[linearBlocks],
                                         new RealVector[blockCount], new RealVector[blockCount], signChangeCount);
        int index = 0;
        if (eqConstraint != null) {
            blocks.set(index++, eqConstraint, eqConstraint.getA(), n);
        }
        // Subclasses may override the Jacobian of the supplied constraint.
        if (iqConstraint != null) {
            final RealMatrix coefficients = iqConstraint.getClass() == LinearInequalityConstraint.class ?
                    iqConstraint.getA() : iqConstraint.jacobian(new ArrayRealVector(n));
            blocks.set(index++, iqConstraint, coefficients, n);
        }
        if (bqConstraint != null) {
            final RealMatrix coefficients = bqConstraint.getClass() == LinearBoundedConstraint.class ?
                    bqConstraint.getA() : bqConstraint.jacobian(new ArrayRealVector(n));
            blocks.set(index++, bqConstraint, coefficients, n);
        }
        if (hasBounds) {
            final RealVector lower = lowerBounds == null ?
                new ArrayRealVector(n, Double.NEGATIVE_INFINITY) : new ArrayRealVector(lowerBounds, false);
            final RealVector upper = upperBounds == null ?
                new ArrayRealVector(n, Double.POSITIVE_INFINITY) : new ArrayRealVector(upperBounds, false);
            MathUtils.checkDimension(lower.getDimension(), n);
            MathUtils.checkDimension(upper.getDimension(), n);
            blocks.lowers()[index] = lower;
            blocks.uppers()[index] = upper;
        }
        return blocks;
    }

    /**
     * Select the effective rows of the original constraint blocks.
     * @param h symmetric Hessian
     * @param q linear term
     * @param blocks constraints in the original row order
     * @param initialX initial primal iterate
     * @return solution with multipliers in the original row order
     */
    private LagrangeSolution solveWithEffectiveConstraints(final RealMatrix h,
                                                           final RealVector q, final Blocks blocks,
                                                           final RealVector initialX) {
        int m = 0;
        for (final RealVector lower : blocks.lowers()) {
            m = Math.addExact(m, lower.getDimension());
        }
        final int[] rowMap = new int[m];
        int retained = 0;
        int signChanges = 0;
        int firstRow = 0;
        for (int b = 0; b < blocks.lowers().length; ++b) {
            final RealVector lower = blocks.lowers()[b];
            final RealVector upper = blocks.uppers()[b];
            MathUtils.checkDimension(upper.getDimension(), lower.getDimension());
            for (int i = 0; i < lower.getDimension(); ++i) {
                final double lo = lower.getEntry(i);
                final double hi = upper.getEntry(i);
                if (!(lo <= hi) || lo == Double.POSITIVE_INFINITY || hi == Double.NEGATIVE_INFINITY) {
                    throw invalid("Invalid constraint bounds");
                }
                final boolean free = lo == Double.NEGATIVE_INFINITY && hi == Double.POSITIVE_INFINITY;
                rowMap[firstRow + i] = free ? -1 : retained++;
                if (!free && firstRow + i < blocks.signChangeCount()) {
                    ++signChanges;
                }
            }
            firstRow += lower.getDimension();
        }

        final LagrangeSolution reduced;
        if (retained == 0) {
            reduced = solveUnconstrained(h, q, initialX);
        } else {
            final ADMMQPMatrices.Constraints a =
                    new ADMMQPMatrices.Constraints(h.getColumnDimension(), blocks.matrices(), rowMap, retained);
            final RealVector lower = effectiveBounds(blocks.lowers(), rowMap, retained);
            final RealVector upper = effectiveBounds(blocks.uppers(), rowMap, retained);
            reduced = solveConstrained(new Problem(h, a, q, lower, upper), initialX, signChanges);
        }
        if (retained == m) {
            return reduced;
        }

        // A free row has zero multiplier and projects to its original value.
        final RealVector lambda = new ArrayRealVector(m);
        final RealVector z = new ArrayRealVector(m);
        final RealVector x = reduced.getX();
        int start = 0;
        for (final RealMatrix block : blocks.matrices()) {
            final int offset = start;
            ADMMQPMatrices.forEachEntry(block, (row, column, value) -> {
                if (rowMap[offset + row] < 0) {
                    z.addToEntry(offset + row, value * x.getEntry(column));
                }
            });
            start += block.getRowDimension();
        }
        for (int i = 0; i < m; ++i) {
            if (rowMap[i] >= 0) {
                lambda.setEntry(i, reduced.getLambda().getEntry(rowMap[i]));
                z.setEntry(i, lastZ.getEntry(rowMap[i]));
            } else if (i >= start) {
                z.setEntry(i, x.getEntry(i - start));
            }
        }
        lastZ = z;
        return new LagrangeSolution(x, lambda, reduced.getValue());
    }

    /**
     * Solve a linearly constrained convex quadratic program using sparse ADMM.
     * @param problem effective constrained problem
     * @param initialX initial primal iterate
     * @param signChangeCount number of equality and lower inequality multipliers
     * @return final iterate in the Hipparchus multiplier convention
     */
    private LagrangeSolution solveConstrained(final Problem problem, final RealVector initialX,
                                              final int signChangeCount) {
        final HotStart previous = hotStart;
        hotStart = null;
        final int[] rowMap = problem.a().rowMap();
        final int m = problem.a().rows();
        final boolean warm = settings.isHotStart() && previous != null &&
                             previous.x().getDimension() == initialX.getDimension() &&
                             previous.y().getDimension() == rowMap.length;
        final RealVector x = warm ? previous.x() : initialX;
        final RealVector y = warm && m == rowMap.length ? previous.y() : new ArrayRealVector(m);
        if (warm && m < rowMap.length) {
            for (int i = 0; i < rowMap.length; ++i) {
                if (rowMap[i] >= 0) {
                    y.setEntry(rowMap[i], previous.y().getEntry(i));
                }
            }
        }

        final ADMMQPSparseKKT kkt;
        try {
            kkt = new ADMMQPSparseKKT(problem.h(), problem.a(), problem.q(), problem.lower(), problem.upper(), settings);
        } catch (MathIllegalArgumentException ex) {
            status = TerminationStatus.FACTORIZATION_FAILED;
            stats.factorFailures = 1;
            return solution(new ADMMQPSolution(x, null, y, problem.a().operate(x)), signChangeCount);
        }
        final RealVector z = warm ? kkt.projectStart(x, y) : problem.a().operate(x);
        final ADMMQPSolution state = iterateConstrained(kkt, problem, new ADMMQPSolution(x, null, y, z));
        if (settings.isHotStart() && status == TerminationStatus.SOLVED) {
            RealVector multipliers = state.getLambda();
            if (m < rowMap.length) {
                multipliers = new ArrayRealVector(rowMap.length);
                for (int i = 0; i < rowMap.length; ++i) {
                    if (rowMap[i] >= 0) {
                        multipliers.setEntry(i, state.getLambda().getEntry(rowMap[i]));
                    }
                }
            }
            hotStart = new HotStart(state.getX(), multipliers);
        }
        return solution(state, signChangeCount);
    }

    /**
     * Iterate from the specified primal-dual state within the current iteration budget.
     * @param kkt regularized system for the current problem
     * @param problem effective problem
     * @param start initial ADMM state
     * @return last finite internal iterate
     */
    private ADMMQPSolution iterateConstrained(final ADMMQPSparseKKT kkt, final Problem problem,
                                              final ADMMQPSolution start) {
        final double epsAbs = settings.getEpsAbs();
        final double epsRel = settings.getEpsRel();
        final double qNorm = problem.q().getLInfNorm();
        ADMMQPSolution state = start;
        double bound = INITIAL_BOUND;
        status = TerminationStatus.MAX_ITERATIONS;

        while (getIterations() < getMaxIterations()) {
            final ADMMQPSolution next = kkt.iterate(state.getX(), state.getLambda(), state.getZ());
            incrementIterationCount();

            // Residuals use the products at the accepted primal iterate.
            final RealVector ax = kkt.getLastAx();
            final RealVector hx = kkt.getLastHx();
            final RealVector aty = problem.a().preMultiply(next.getLambda());
            final double rp = primalResidual(ax, next.getZ());
            final double rd = dualResidual(hx, problem.q(), aty);
            final double residual = Math.max(rp, rd);
            if (!Double.isFinite(residual) || !isFinite(next.getX()) || !isFinite(next.getLambda())) {
                status = TerminationStatus.NUMERICAL_FAILURE;
                break;
            }
            state = next;
            stats.primalResidual = rp;
            stats.dualResidual = rd;
            stats.linearResidual = kkt.getLinearError();

            // Relative magnitudes are skipped when the relative tolerance is zero.
            final double primalMagnitude = epsRel == 0.0 ? 0.0 :
                Math.max(ax.getLInfNorm(), state.getZ().getLInfNorm());
            final double dualMagnitude = epsRel == 0.0 ? 0.0 :
                Math.max(hx.getLInfNorm(), Math.max(aty.getLInfNorm(), qNorm));
            if (rp < epsAbs + epsRel * primalMagnitude && rd < epsAbs + epsRel * dualMagnitude) {
                status = TerminationStatus.SOLVED;
                break;
            }
            if (getIterations() >= getMaxIterations()) {
                break;
            }
            if (!Double.isFinite(stats.linearResidual)) {
                status = TerminationStatus.NUMERICAL_FAILURE;
                break;
            }
            if (!settings.updateRho()) {
                continue;
            }

            // Lower the penalty bound when the linear solve limits QP accuracy.
            if (stats.linearResidual >= residual) {
                bound *= BOUND_REDUCTION;
                if (bound < 1.0) {
                    status = TerminationStatus.PENALTY_LIMIT;
                    break;
                }
            }
            try {
                if (kkt.updateIndividualPenalties(bound, settings.getRhoUpdateFactor())) {
                    ++stats.penaltyUpdates;
                }
            } catch (MathIllegalArgumentException ex) {
                status = TerminationStatus.FACTORIZATION_FAILED;
                break;
            }
        }

        recordLinearDiagnostics(kkt);
        if (status == TerminationStatus.SOLVED && settings.isPolish()) {
            state = polish(problem, state);
        }
        return state;
    }

    /** Compute the primal residual norm without allocating a difference vector.
     * @param ax constraint product
     * @param z projected point
     * @return infinity norm of Ax - z
     */
    private static double primalResidual(final RealVector ax, final RealVector z) {
        double norm = 0.0;
        for (int i = 0; i < ax.getDimension(); ++i) {
            norm = Math.max(norm, Math.abs(ax.getEntry(i) - z.getEntry(i)));
        }
        return norm;
    }

    /** Compute the dual residual norm without allocating intermediate sums.
     * @param hx Hessian product
     * @param q linear term
     * @param aty transposed constraint product
     * @return infinity norm of Hx + q + A^T y
     */
    private static double dualResidual(final RealVector hx, final RealVector q, final RealVector aty) {
        double norm = 0.0;
        for (int i = 0; i < hx.getDimension(); ++i) {
            norm = Math.max(norm, Math.abs(hx.getEntry(i) + q.getEntry(i) + aty.getEntry(i)));
        }
        return norm;
    }

    /**
     * Try to improve a converged state by active-set polishing.
     * @param problem effective problem
     * @param state converged ADMM state
     * @return the polished state if accepted, otherwise the input state
     */
    private ADMMQPSolution polish(final Problem problem, final ADMMQPSolution state) {
        final SparseADMMFinalPolish.Result polished = SparseADMMFinalPolish.polish(
                problem.h(), problem.a(), problem.q(), problem.lower(), problem.upper(), state,
                settings.getEpsAbs(), settings.getEpsRel(), settings.getPolishMax());
        stats.numericFactors += polished.numericFactors();
        stats.linearCorrections += polished.linearSolves();
        stats.factorFailures += polished.factorFailures();
        if (!polished.accepted()) {
            return state;
        }
        stats.primalResidual = polished.primalResidual();
        stats.dualResidual = polished.dualResidual();
        ++stats.acceptedCorrections;
        return polished.state();
    }

    /**
     * Solve an unconstrained convex quadratic program by proximal iteration.
     * The matrix H + sigma I is factored only once; no dual variables, penalty
     * updates or artificial constraint rows are introduced.
     * @param h symmetric Hessian
     * @param q linear objective coefficient
     * @param initialX initial primal iterate
     * @return final primal iterate with an empty multiplier vector
     */
    private LagrangeSolution solveUnconstrained(final RealMatrix h,
                                                final RealVector q, final RealVector initialX) {
        hotStart = null;
        final RealVector empty = new ArrayRealVector(0);
        final double epsAbs = settings.getEpsAbs();
        final double epsRel = settings.getEpsRel();
        final double qNorm = q.getLInfNorm();
        RealVector x = initialX;
        stats.primalResidual = 0.0;
        status = TerminationStatus.MAX_ITERATIONS;

        final ADMMQPSparseKKT kkt;
        try {
            kkt = new ADMMQPSparseKKT(h, null, q, empty, empty, settings);
        } catch (MathIllegalArgumentException ex) {
            status = TerminationStatus.FACTORIZATION_FAILED;
            stats.factorFailures = 1;
            return solution(new ADMMQPSolution(x, null, empty, empty), 0);
        }

        while (getIterations() < getMaxIterations()) {
            final RealVector next = kkt.iterateUnconstrained(x);
            incrementIterationCount();
            final RealVector hx = kkt.getLastHx();
            final double rd = hx.add(q).getLInfNorm();
            if (!Double.isFinite(rd) || !isFinite(next)) {
                status = TerminationStatus.NUMERICAL_FAILURE;
                break;
            }
            x = next;
            stats.dualResidual = rd;
            stats.linearResidual = kkt.getLinearError();

            final double magnitude = epsRel == 0.0 ? 0.0 : Math.max(hx.getLInfNorm(), qNorm);
            if (rd < epsAbs + epsRel * magnitude) {
                status = TerminationStatus.SOLVED;
                break;
            }
            if (!Double.isFinite(stats.linearResidual)) {
                status = TerminationStatus.NUMERICAL_FAILURE;
                break;
            }
        }
        recordLinearDiagnostics(kkt);
        return solution(new ADMMQPSolution(x, null, empty, empty), 0);
    }

    /**
     * Record the linear-solver diagnostics before any optional polishing.
     * @param kkt sparse linear solver for the current problem
     */
    private void recordLinearDiagnostics(final ADMMQPSparseKKT kkt) {
        stats.numericFactors = kkt.getNumericFactors();
        stats.factorFailures = kkt.getFactorFailures();
        stats.linearCorrections = kkt.getLinearCorrections();
        stats.acceptedCorrections = kkt.getAcceptedLinearCorrections();
    }

    /** {@inheritDoc} */
    @Override
    public ConvergenceChecker<LagrangeSolution> getConvergenceChecker() {
        return (iteration, previous, current) -> isConverged();
    }

    /** Reset all per-optimization diagnostics before a fresh solve. */
    private void resetDiagnostics() {
        status = TerminationStatus.NOT_STARTED;
        lastZ = null;
        stats = new Diagnostics();
    }

    /** Reuse a single unfiltered vector or assemble the effective bounds in one pass.
     * @param blocks bound vectors in input order
     * @param rowMap effective row indices
     * @param retained number of effective rows
     * @return bound vector for the effective system
     */
    private static RealVector effectiveBounds(final RealVector[] blocks, final int[] rowMap, final int retained) {
        if (blocks.length == 1 && retained == rowMap.length) {
            return blocks[0];
        }
        final RealVector result = new ArrayRealVector(retained);
        int row = 0;
        for (final RealVector block : blocks) {
            for (int i = 0; i < block.getDimension(); ++i) {
                final int target = rowMap[row++];
                if (target >= 0) {
                    result.setEntry(target, block.getEntry(i));
                }
            }
        }
        return result;
    }

    /**
     * Check the Hessian for symmetry and finite coefficients.
     * Positive semidefiniteness remains an assumption on the input QP;
     * the KKT factorization checks its expected inertia.
     * @param h Hessian supplied by the objective
     */
    private static void validateHessian(final RealMatrix h) {
        ADMMQPMatrices.forEachEntry(h, (row, column, value) -> {
            if (!Double.isFinite(value) || value != h.getEntry(column, row)) {
                throw invalid("The Hessian must be finite and symmetric");
            }
        });
    }

    /**
     * Check that the stored matrix entries are finite.
     * @param matrix matrix to validate
     */
    private static void validateFinite(final RealMatrix matrix) {
        ADMMQPMatrices.forEachEntry(matrix, (row, column, value) -> {
            if (!Double.isFinite(value)) {
                throw invalid("Non-finite matrix coefficient");
            }
        });
    }

    /**
     * Check that a vector is finite.
     * @param vector vector to validate
     */
    private static void validateFinite(final RealVector vector) {
        if (!isFinite(vector)) {
            throw invalid("Non-finite vector coefficient");
        }
    }

    /**
     * Check whether all entries are finite.
     * @param vector vector to check
     * @return true if the vector contains neither NaN nor infinity
     */
    private static boolean isFinite(final RealVector vector) {
        for (int i = 0; i < vector.getDimension(); ++i) {
            if (!Double.isFinite(vector.getEntry(i))) {
                return false;
            }
        }
        return true;
    }

    /**
     * Create an exception for invalid optimization data.
     * @param message diagnostic message
     * @return argument exception
     */
    private static MathIllegalArgumentException invalid(final String message) {
        return new MathIllegalArgumentException(LocalizedCoreFormats.SIMPLE_MESSAGE, message);
    }

    /**
     * Return the last finite iterate in the Hipparchus multiplier convention.
     * @param state internal ADMM state
     * @param signChangeCount number of equality and lower inequality rows
     * @return point, multipliers and original objective value
     */
    private LagrangeSolution solution(final ADMMQPSolution state, final int signChangeCount) {
        lastZ = state.getZ().copy();
        final RealVector lambda = state.getLambda().copy();
        for (int i = 0; i < signChangeCount; ++i) {
            lambda.setEntry(i, -lambda.getEntry(i));
        }
        return new LagrangeSolution(state.getX().copy(), lambda, function.value(state.getX()));
    }

    /**
     * Check whether both QP residuals satisfied their thresholds.
     * @return true if the optimizer terminated with SOLVED
     */
    public boolean isConverged() {
        return status == TerminationStatus.SOLVED;
    }

    /**
     * Get termination reason of the last optimization.
     * @return termination reason of the last optimization
     */
    public TerminationStatus getTerminationStatus() {
        return status;
    }

    /**
     * Get original-coordinate primal residual infinity norm.
     * @return original-coordinate primal residual infinity norm
     */
    public double getPrimalResidual() {
        return stats.primalResidual;
    }

    /**
     * Get original-coordinate dual residual infinity norm.
     * @return original-coordinate dual residual infinity norm
     */
    public double getDualResidual() {
        return stats.dualResidual;
    }

    /**
     * Get compensated residual of the last ADMM KKT linear solve.
     * @return compensated residual of the last ADMM KKT linear solve
     */
    public double getLinearResidual() {
        return stats.linearResidual;
    }

    /**
     * Get number of successful numeric LDL factorizations, including final polishing.
     * @return number of successful numeric LDL factorizations
     */
    public int getNumericFactors() {
        return stats.numericFactors;
    }

    /**
     * Get number of auxiliary linear solves, including the final polishing solves.
     * @return number of auxiliary linear solves
     */
    public int getLinearCorrections() {
        return stats.linearCorrections;
    }

    /**
     * Get number of accepted iterative and final polishing correction candidates.
     * @return number of accepted correction candidates
     */
    public int getAcceptedCorrections() {
        return stats.acceptedCorrections;
    }

    /**
     * Get number of failed numeric factorizations.
     * @return number of failed numeric factorizations
     */
    public int getFactorFailures() {
        return stats.factorFailures;
    }

    /**
     * Get number of successful individual penalty updates.
     * @return number of successful individual penalty updates
     */
    public int getPenaltyUpdates() {
        return stats.penaltyUpdates;
    }

    /**
     * Get a defensive copy of the last projected constraint iterate.
     * @return projected point in stacked row order, or null before a solve
     */
    public RealVector getLastProjectedPoint() {
        return lastZ == null ? null : lastZ.copy();
    }
}
