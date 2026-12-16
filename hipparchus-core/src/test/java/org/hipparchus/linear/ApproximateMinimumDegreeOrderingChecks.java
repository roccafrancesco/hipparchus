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

package org.hipparchus.linear;

import java.util.Arrays;
import java.util.Random;
import org.hipparchus.exception.MathIllegalArgumentException;

/** Executable checks shared by the JUnit regression tests. */
public final class ApproximateMinimumDegreeOrderingChecks {
    private ApproximateMinimumDegreeOrderingChecks() { }
    private static void check(boolean condition, String detail) {
        if (!condition) throw new AssertionError(detail);
    }
    static void validatePermutation(int[] p, int n) {
        check(p.length==n,"dimension");
        boolean[] seen=new boolean[n];
        for(int i:p){check(i>=0&&i<n&&!seen[i],"not a permutation");seen[i]=true;}
    }
    static CompressedSparseColumnMatrix star(int n) {
        int[] p=new int[n+1];int[] i=new int[2*n-1];double[] v=new double[2*n-1];
        p[1]=1;v[0]=n;
        for(int j=1;j<n;j++){int k=2*j-1;i[k]=0;i[k+1]=j;v[k]=.5;v[k+1]=-2;p[j+1]=k+2;}
        return new CompressedSparseColumnMatrix(n,n,p,i,v);
    }
    static void starFill() {
        int n=1001;var a=star(n);int[] p=ApproximateMinimumDegreeOrdering.order(a);
        validatePermutation(p,n);check(p[n-1]==0,"dense vertex must be postponed");
        check(SparseQuasiDefiniteLDLDecomposition.analyzeUpperTriangle(a,p).getStrictLowerNonZeroCount()==n-1,"star fill");
        check(SparseQuasiDefiniteLDLDecomposition.analyzeUpperTriangle(a,null).getStrictLowerNonZeroCount()==n*(n-1)/2,"natural order fill");
    }
    static void solveAndRefactor() {
        int n=10001;var a=star(n);int[] p=ApproximateMinimumDegreeOrdering.order(a);
        validatePermutation(p,n);var sym=SparseQuasiDefiniteLDLDecomposition.analyzeUpperTriangle(a,p);
        var f=sym.factor(a.getValues());check(f.getPositivePivotCount()==1&&f.getNegativePivotCount()==n-1,"inertia");
        var x=new ArrayRealVector(n,1.0);RealVector rhs=new ArrayRealVector(n);
        rhs.setEntry(0,n+0.5*(n-1));for(int j=1;j<n;j++)rhs.setEntry(j,-1.5);
        check(f.solve(rhs).subtract(x).getLInfNorm()<1e-12,"star solve");
        double[] values=a.getValues();values[0]+=2;rhs.addToEntry(0,2);
        check(sym.factor(values).solve(rhs).subtract(x).getLInfNorm()<1e-12,"refactor solve");
    }
    static void identityAndDisconnected() {
        int n=128;int[] p=new int[n+1],i=new int[n];double[] v=new double[n];Arrays.fill(v,1);
        for(int j=0;j<n;j++){p[j]=j;i[j]=j;}p[n]=n;
        var a=new CompressedSparseColumnMatrix(n,n,p,i,v);
        check(Arrays.equals(i,ApproximateMinimumDegreeOrdering.order(a)),"identity order");
        check(SparseQuasiDefiniteLDLDecomposition.analyzeUpperTriangle(a,i).getStrictLowerNonZeroCount()==0,"identity fill");
        var single=new CompressedSparseColumnMatrix(1,1,new int[]{0,1},new int[]{0},new double[]{1});
        check(Arrays.equals(new int[]{0},ApproximateMinimumDegreeOrdering.order(single)),"single order");
        var noDiag=new CompressedSparseColumnMatrix(4,4,new int[]{0,0,1,1,2},new int[]{0,2},new double[]{1,1});
        validatePermutation(ApproximateMinimumDegreeOrdering.order(noDiag),4);
    }
    static void invalidInput() {
        var nonsquare=new CompressedSparseColumnMatrix(2,3);
        try{ApproximateMinimumDegreeOrdering.order(nonsquare);throw new AssertionError("rectangular accepted");}catch(MathIllegalArgumentException expected){ }
        var lower=new CompressedSparseColumnMatrix(2,2,new int[]{0,1,1},new int[]{1},new double[]{1});
        try{ApproximateMinimumDegreeOrdering.order(lower);throw new AssertionError("lower triangle accepted");}catch(MathIllegalArgumentException expected){ }
    }
    static void deterministic() {
        Random r=new Random(731);int n=300;var a=new CompressedSparseColumnMatrix(n,n);
        for(int j=0;j<n;j++){a.setEntry(j,j,1);for(int i=0;i<j;i++)if(r.nextDouble()<.025)a.setEntry(i,j,1);}
        int[] p=ApproximateMinimumDegreeOrdering.order(a);validatePermutation(p,n);
        check(Arrays.equals(p,ApproximateMinimumDegreeOrdering.order(a)),"determinism");
        check(SparseQuasiDefiniteLDLDecomposition.analyzeUpperTriangle(a,p).getStrictLowerNonZeroCount()<SparseQuasiDefiniteLDLDecomposition.analyzeUpperTriangle(a,null).getStrictLowerNonZeroCount(),"random fill");
    }
    public static void main(String[] args) {
        identityAndDisconnected();
        invalidInput();
        starFill();
        solveAndRefactor();
        deterministic();
    }
}
