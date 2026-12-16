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

import java.util.Arrays;

import org.hipparchus.exception.LocalizedCoreFormats;
import org.hipparchus.exception.MathIllegalArgumentException;
import org.hipparchus.linear.ArrayRealVector;
import org.hipparchus.linear.CompressedSparseColumnMatrix;
import org.hipparchus.linear.DiagonalMatrix;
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

    /** Initial penalty for each constraint. */
    private static final double INITIAL_RHO = 0.1;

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
    private record Problem(CompressedSparseColumnMatrix h, CompressedSparseColumnMatrix a,
                           RealVector q, RealVector lower, RealVector upper) { }

    /**
     * Constraint blocks in the Hipparchus row order: equalities, lower inequalities,
     * bounded rows, variable bounds.
     * @param matrices coefficient matrix of each block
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
            matrices[index] = matrix;
            lowers[index] = lower;
            uppers[index] = constraint.getUpperBound();
        }
    }

    /**
     * State of a solved constrained problem.
     * @param kkt system containing the individual penalties and LDL factors
     * @param x primal point
     * @param y signed multipliers before conversion to the public convention
     * @param rows original to effective row map
     * @param sigma configured initial regularization
     */
    private record HotStart(ADMMQPSparseKKT kkt, RealVector x, RealVector y, int[] rows, double sigma) { }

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
        /** Attempted second-direction triangular solves. */
        private int secondCorrections;
        /** Accepted GMRES candidates. */
        private int acceptedSecondCorrections;
        /** Failed numeric factorizations. */
        private int factorFailures;
        /** Successful individual penalty updates. */
        private int penaltyUpdates;
        /** Cold restarts. */
        private int coldRestarts;
        /** Whether the optimization started with a retained factorization. */
        private boolean reusedFactors;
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
        validateSettings();
        if (function == null) {
            throw invalid("Missing quadratic objective");
        }

        final int n = function.dim();
        final RealMatrix p = function.getP();
        final CompressedSparseColumnMatrix h = p instanceof CompressedSparseColumnMatrix c ?
            c : new CompressedSparseColumnMatrix(p);
        final RealVector q = function.getQ();
        MathUtils.checkDimension(h.getColumnDimension(), n);
        validateHessian(h);
        validateFinite(q);
        if (!Double.isFinite(function.getD())) {
            throw invalid("Non-finite objective constant");
        }

        final Blocks blocks = collectBlocks(n);
        final double[] start = getStartPoint();
        final RealVector initialX = start == null ? new ArrayRealVector(n) : new ArrayRealVector(start);
        MathUtils.checkDimension(initialX.getDimension(), n);
        validateFinite(initialX);
        if (blocks.matrices().length == 0) {
            return solveUnconstrained(h, q, initialX);
        }

        final CompressedSparseColumnMatrix a = ADMMQPMatrices.stack(n, blocks.matrices());
        final int m = a.getRowDimension();
        final RealVector l = concatenate(blocks.lowers(), m);
        final RealVector u = concatenate(blocks.uppers(), m);
        validateBounds(l, u);
        validateFinite(a);
        return solveWithEffectiveConstraints(new Problem(h, a, q, l, u), initialX, blocks.signChangeCount());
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
        final int blockCount = (eqConstraint == null ? 0 : 1) +
                               (iqConstraint == null ? 0 : 1) +
                               (bqConstraint == null ? 0 : 1) + (hasBounds ? 1 : 0);
        final int signChangeCount = Math.addExact(eqConstraint == null ? 0 : eqConstraint.dimY(),
                                                  iqConstraint == null ? 0 : iqConstraint.dimY());
        final Blocks blocks = new Blocks(new RealMatrix[blockCount], new RealVector[blockCount],
                                         new RealVector[blockCount], signChangeCount);
        int index = 0;
        if (eqConstraint != null) {
            blocks.set(index++, eqConstraint, eqConstraint.getA(), n);
        }
        if (iqConstraint != null) {
            blocks.set(index++, iqConstraint, iqConstraint.jacobian(new ArrayRealVector(n)), n);
        }
        if (bqConstraint != null) {
            blocks.set(index++, bqConstraint, bqConstraint.jacobian(new ArrayRealVector(n)), n);
        }
        if (hasBounds) {
            final RealVector lower = lowerBounds == null ?
                new ArrayRealVector(n, Double.NEGATIVE_INFINITY) : new ArrayRealVector(lowerBounds);
            final RealVector upper = upperBounds == null ?
                new ArrayRealVector(n, Double.POSITIVE_INFINITY) : new ArrayRealVector(upperBounds);
            MathUtils.checkDimension(lower.getDimension(), n);
            MathUtils.checkDimension(upper.getDimension(), n);
            final RealMatrix identity = new DiagonalMatrix(new ArrayRealVector(n, 1.0).toArray(), false);
            blocks.matrices()[index] = identity;
            blocks.lowers()[index] = lower;
            blocks.uppers()[index] = upper;
        }
        return blocks;
    }

    /**
     * Omit unconstrained rows (both bounds infinite) from the KKT system and
     * restore the original row order afterwards. Removed rows have zero
     * multipliers. This may change the ADMM trajectory.
     * @param problem problem with the original stacked constraints
     * @param initialX initial primal iterate
     * @param signChangeCount number of equality and lower inequality multipliers
     * @return final iterate with multipliers in the original row order
     */
    private LagrangeSolution solveWithEffectiveConstraints(final Problem problem, final RealVector initialX,
                                                           final int signChangeCount) {
        final int m = problem.a().getRowDimension();
        final int[] rowMap = new int[m];
        int retained = 0;
        int retainedSignChanges = 0;
        for (int i = 0; i < m; ++i) {
            final boolean free = problem.lower().getEntry(i) == Double.NEGATIVE_INFINITY &&
                                 problem.upper().getEntry(i) == Double.POSITIVE_INFINITY;
            rowMap[i] = free ? -1 : retained++;
            if (!free && i < signChangeCount) {
                ++retainedSignChanges;
            }
        }
        if (retained == m) {
            return solveConstrained(problem, initialX, signChangeCount, rowMap);
        }

        final LagrangeSolution reduced;
        if (retained == 0) {
            reduced = solveUnconstrained(problem.h(), problem.q(), initialX);
        } else {
            final RealVector lower = new ArrayRealVector(retained);
            final RealVector upper = new ArrayRealVector(retained);
            for (int i = 0; i < m; ++i) {
                if (rowMap[i] >= 0) {
                    lower.setEntry(rowMap[i], problem.lower().getEntry(i));
                    upper.setEntry(rowMap[i], problem.upper().getEntry(i));
                }
            }
            final Problem effective = new Problem(problem.h(), ADMMQPMatrices.selectRows(problem.a(), rowMap, retained),
                                                  problem.q(), lower, upper);
            reduced = solveConstrained(effective, initialX, retainedSignChanges, rowMap);
        }

        // Removed rows are evaluated at the final primal point (always feasible,
        // zero multiplier); retained rows keep the actual ADMM projected values.
        final RealVector lambda = new ArrayRealVector(m);
        final RealVector z = problem.a().operate(reduced.getX());
        for (int i = 0; i < m; ++i) {
            if (rowMap[i] >= 0) {
                lambda.setEntry(i, reduced.getLambda().getEntry(rowMap[i]));
                z.setEntry(i, lastZ.getEntry(rowMap[i]));
            }
        }
        lastZ = z;
        return new LagrangeSolution(reduced.getX(), lambda, reduced.getValue());
    }

    /**
     * Solve a linearly constrained convex quadratic program using sparse ADMM.
     * Reuses the previous factorization when hot starts are enabled and compatible.
     * @param problem effective constrained problem
     * @param initialX initial primal iterate
     * @param signChangeCount number of equality and lower inequality multipliers
     * @param rowMap original to effective constraint row map
     * @return final iterate in the Hipparchus multiplier convention
     */
    private LagrangeSolution solveConstrained(final Problem problem, final RealVector initialX,
                                              final int signChangeCount, final int[] rowMap) {
        final HotStart previous = hotStart;
        hotStart = null;
        if (canReuse(previous, problem, rowMap)) {
            stats.reusedFactors = true;
            final ADMMQPSparseKKT kkt = previous.kkt();
            kkt.updateProblem(problem.h(), problem.a(), problem.q(), problem.lower(), problem.upper(),
                              settings.getEpsAbs(), settings.getEpsRel(), settings.isGmresEnabled());
            final RealVector z = kkt.projectStart(previous.x(), previous.y());
            final ADMMQPSolution state = iterateConstrained(kkt, problem,
                    new ADMMQPSolution(previous.x(), null, previous.y(), z), rowMap);
            if (status != TerminationStatus.PENALTY_LIMIT) {
                return solution(state, signChangeCount);
            }
            // The hot attempt hit the penalty limit: restart cold.
            ++stats.coldRestarts;
            stats.primalResidual = Double.NaN;
            stats.dualResidual = Double.NaN;
            stats.linearResidual = Double.NaN;
        }

        final ADMMQPSolution start = new ADMMQPSolution(initialX, null,
                new ArrayRealVector(problem.a().getRowDimension()), problem.a().operate(initialX));
        final ADMMQPSparseKKT kkt;
        try {
            kkt = new ADMMQPSparseKKT(problem.h(), problem.a(), problem.q(), problem.lower(), problem.upper(),
                                      INITIAL_RHO, settings.getSigma(), settings.getEpsAbs(), settings.getEpsRel(),
                                      settings.isGmresEnabled(), stats.factorFailures);
        } catch (MathIllegalArgumentException ex) {
            status = TerminationStatus.FACTORIZATION_FAILED;
            ++stats.factorFailures;
            return solution(start, signChangeCount);
        }
        return solution(iterateConstrained(kkt, problem, start, rowMap), signChangeCount);
    }

    /**
     * Check whether a retained solved state can warm-start the current problem.
     * @param previous retained state (may be null)
     * @param problem current effective problem
     * @param rowMap original to effective row map
     * @return true if hot starts are enabled and the structure matches
     */
    private boolean canReuse(final HotStart previous, final Problem problem, final int[] rowMap) {
        return settings.isHotStart() && previous != null &&
               previous.sigma() == settings.getSigma() &&
               Arrays.equals(previous.rows(), rowMap) &&
               previous.kkt().matches(problem.h(), problem.a());
    }

    /**
     * Iterate from the specified primal-dual state within the current iteration budget.
     * @param kkt regularized system for the current problem
     * @param problem effective problem
     * @param start initial ADMM state
     * @param rowMap original to effective constraint row map
     * @return last finite internal iterate
     */
    private ADMMQPSolution iterateConstrained(final ADMMQPSparseKKT kkt, final Problem problem,
                                              final ADMMQPSolution start, final int[] rowMap) {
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
            final double rp = ax.subtract(next.getZ()).getLInfNorm();
            final double rd = hx.add(problem.q()).add(aty).getLInfNorm();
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
        if (status == TerminationStatus.SOLVED && settings.isPolishing()) {
            state = polish(problem, state);
        }
        if (settings.isHotStart() && status == TerminationStatus.SOLVED) {
            hotStart = new HotStart(kkt, state.getX(), state.getLambda(), rowMap, settings.getSigma());
        }
        return state;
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
                settings.getEpsAbs(), settings.getEpsRel(), settings.getPolishIteration());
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
    private LagrangeSolution solveUnconstrained(final CompressedSparseColumnMatrix h,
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
            kkt = new ADMMQPSparseKKT(h, null, q, empty, empty, INITIAL_RHO, settings.getSigma(),
                                      epsAbs, epsRel, settings.isGmresEnabled(), 0);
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
     * Accumulate linear-solver diagnostics within one optimization.
     * @param kkt sparse linear solver used for the last attempt
     */
    private void recordLinearDiagnostics(final ADMMQPSparseKKT kkt) {
        stats.numericFactors += kkt.getNumericFactors();
        // The KKT counter already includes failures from a preceding hot attempt.
        stats.factorFailures = kkt.getFactorFailures();
        stats.linearCorrections += kkt.getLinearCorrections();
        stats.acceptedCorrections += kkt.getAcceptedLinearCorrections();
        stats.secondCorrections += kkt.getSecondCorrections();
        stats.acceptedSecondCorrections += kkt.getAcceptedSecondCorrections();
    }

    /** Check that the supplied settings satisfy the solver's requirements. */
    private void validateSettings() {
        if (settings.isScaling()) {
            throw invalid("Scaling is not supported by this optimizer");
        }
        if (settings.getAlpha() != SparseADMMQPOption.DEFAULT_ALPHA ||
            settings.getRhoMin() != SparseADMMQPOption.DEFAULT_RHO_MIN ||
            settings.getRhoMax() != SparseADMMQPOption.DEFAULT_RHO_MAX ||
            settings.getMaxRhoIteration() != SparseADMMQPOption.DEFAULT_MAX_RHO_ITERATION ||
            settings.getEpsInfeasible() != SparseADMMQPOption.DEFAULT_EPS_INFEASIBLE) {
            throw invalid("Unsupported ADMM option");
        }
        if (!(settings.getSigma() > 0.0) || !Double.isFinite(settings.getSigma())) {
            throw invalid("Invalid sigma");
        }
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

    /**
     * Concatenate constraint bounds in stacked matrix row order.
     * @param blocks bound vectors
     * @param size expected total number of entries
     * @return concatenated vector
     */
    private static RealVector concatenate(final RealVector[] blocks, final int size) {
        final RealVector result = new ArrayRealVector(size);
        int offset = 0;
        for (final RealVector block : blocks) {
            result.setSubVector(offset, block);
            offset += block.getDimension();
        }
        return result;
    }

    /**
     * Check symmetry of the Hessian using only its stored entries.
     * Positive semidefiniteness remains an assumption on the input QP;
     * the KKT factorization checks its expected inertia.
     * @param h Hessian in full CSC storage
     */
    private static void validateHessian(final CompressedSparseColumnMatrix h) {
        h.forEachStoredEntry((row, column, value) -> {
            if (!Double.isFinite(value) || value != h.getEntry(column, row)) {
                throw invalid("The Hessian must be finite and symmetric");
            }
        });
    }

    /**
     * Check that the stored matrix entries are finite.
     * @param matrix matrix to validate
     */
    private static void validateFinite(final CompressedSparseColumnMatrix matrix) {
        matrix.forEachStoredEntry((row, column, value) -> {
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
     * Check consistency of the box bounds. Infinite open endpoints are valid.
     * @param l lower bounds
     * @param u upper bounds
     */
    private static void validateBounds(final RealVector l, final RealVector u) {
        for (int i = 0; i < l.getDimension(); ++i) {
            final double lower = l.getEntry(i);
            final double upper = u.getEntry(i);
            if (!(lower <= upper) || lower == Double.POSITIVE_INFINITY ||
                upper == Double.NEGATIVE_INFINITY) {
                throw invalid("Invalid constraint bounds");
            }
        }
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
     * Get number of attempted second-direction triangular solves.
     * @return number of attempted second-direction triangular solves
     */
    public int getSecondCorrections() {
        return stats.secondCorrections;
    }

    /**
     * Get number of accepted GMRES correction candidates.
     * @return number of accepted GMRES correction candidates
     */
    public int getAcceptedSecondCorrections() {
        return stats.acceptedSecondCorrections;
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
     * Check whether the last optimization started with previously computed factors.
     * @return true if the initial factorization was reused, even after a cold restart
     */
    public boolean isFactorizationReused() {
        return stats.reusedFactors;
    }

    /**
     * Get the number of cold restarts in the last optimization.
     * @return one if the hot attempt reached the penalty limit and restarted, zero otherwise
     */
    public int getColdRestarts() {
        return stats.coldRestarts;
    }

    /**
     * Get a defensive copy of the last projected constraint iterate.
     * @return projected point in stacked row order, or null before a solve
     */
    public RealVector getLastProjectedPoint() {
        return lastZ == null ? null : lastZ.copy();
    }
}