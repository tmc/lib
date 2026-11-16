package pdcost

import (
	"errors"
	"fmt"
	"math"
)

// nnls solves min ||a·x - b|| subject to x >= 0 by the Lawson-Hanson
// active-set method. The rows of a are observations. The tolerance matches
// SciPy's: 10·eps·max(m, n)·||a||₁.
func nnls(a [][]float64, b []float64) ([]float64, error) {
	m := len(a)
	if m == 0 || m != len(b) {
		return nil, errors.New("nnls: empty or mismatched design")
	}
	n := len(a[0])
	for _, row := range a {
		if len(row) != n {
			return nil, errors.New("nnls: ragged design")
		}
	}
	norm1 := 0.0
	for j := 0; j < n; j++ {
		s := 0.0
		for i := range a {
			s += math.Abs(a[i][j])
		}
		norm1 = math.Max(norm1, s)
	}
	tol := 10 * eps * float64(max(m, n)) * norm1

	x := make([]float64, n)
	passive := make([]bool, n)
	gradient := func() []float64 {
		w := make([]float64, n)
		for i, row := range a {
			r := b[i]
			for j, v := range row {
				r -= v * x[j]
			}
			for j, v := range row {
				w[j] += v * r
			}
		}
		return w
	}
	for iter := 0; iter < 3*n+3; iter++ {
		w := gradient()
		t := -1
		for j := range w {
			if !passive[j] && w[j] > tol && (t < 0 || w[j] > w[t]) {
				t = j
			}
		}
		if t < 0 {
			return x, nil
		}
		passive[t] = true
		for {
			z, err := lstsqColumns(a, b, passive)
			if err != nil {
				return nil, err
			}
			alpha, blocked := 1.0, false
			for j := range z {
				if passive[j] && z[j] <= 0 {
					blocked = true
					step := 0.0
					if d := x[j] - z[j]; d > 0 {
						step = x[j] / d
					}
					alpha = min(alpha, step)
				}
			}
			if !blocked {
				copy(x, z)
				break
			}
			for j := range x {
				if passive[j] {
					x[j] += alpha * (z[j] - x[j])
					if x[j] <= tol {
						x[j], passive[j] = 0, false
					}
				}
			}
		}
	}
	return nil, errors.New("nnls: iteration limit")
}

const eps = 0x1p-52

// lstsqColumns returns the least-squares solution of a·x = b over the
// columns marked in use, with every other entry of x zero. It uses
// Householder QR.
func lstsqColumns(a [][]float64, b []float64, use []bool) ([]float64, error) {
	var cols []int
	for j, u := range use {
		if u {
			cols = append(cols, j)
		}
	}
	m, k := len(a), len(cols)
	if m < k {
		return nil, errors.New("nnls: fewer observations than columns")
	}
	q := make([][]float64, m)
	for i := range q {
		q[i] = make([]float64, k+1)
		for c, j := range cols {
			q[i][c] = a[i][j]
		}
		q[i][k] = b[i]
	}
	for c := 0; c < k; c++ {
		norm := 0.0
		for i := c; i < m; i++ {
			norm = math.Hypot(norm, q[i][c])
		}
		if norm == 0 {
			return nil, fmt.Errorf("nnls: column %d is zero", cols[c])
		}
		if q[c][c] > 0 {
			norm = -norm
		}
		// v = x - norm·e, stored in place below the diagonal.
		q[c][c] -= norm
		vv := 0.0
		for i := c; i < m; i++ {
			vv += q[i][c] * q[i][c]
		}
		for j := c + 1; j <= k; j++ {
			d := 0.0
			for i := c; i < m; i++ {
				d += q[i][c] * q[i][j]
			}
			f := 2 * d / vv
			for i := c; i < m; i++ {
				q[i][j] -= f * q[i][c]
			}
		}
		q[c][c] = norm
	}
	x := make([]float64, len(use))
	for c := k - 1; c >= 0; c-- {
		s := q[c][k]
		for j := c + 1; j < k; j++ {
			s -= q[c][j] * x[cols[j]]
		}
		x[cols[c]] = s / q[c][c]
	}
	return x, nil
}

// singularValues returns the singular values of the m×n matrix a (m >= n),
// largest first, by one-sided Jacobi rotation.
func singularValues(a [][]float64) []float64 {
	m := len(a)
	if m == 0 {
		return nil
	}
	n := len(a[0])
	u := make([][]float64, n) // columns
	for j := range u {
		u[j] = make([]float64, m)
		for i := range a {
			u[j][i] = a[i][j]
		}
	}
	for sweep := 0; sweep < 60; sweep++ {
		rotated := false
		for p := 0; p < n; p++ {
			for q := p + 1; q < n; q++ {
				var alpha, beta, gamma float64
				for i := 0; i < m; i++ {
					alpha += u[p][i] * u[p][i]
					beta += u[q][i] * u[q][i]
					gamma += u[p][i] * u[q][i]
				}
				if gamma == 0 || math.Abs(gamma) <= eps*math.Sqrt(alpha*beta) {
					continue
				}
				rotated = true
				zeta := (beta - alpha) / (2 * gamma)
				t := math.Copysign(1, zeta) / (math.Abs(zeta) + math.Sqrt(1+zeta*zeta))
				c := 1 / math.Sqrt(1+t*t)
				s := c * t
				for i := 0; i < m; i++ {
					up, uq := u[p][i], u[q][i]
					u[p][i], u[q][i] = c*up-s*uq, s*up+c*uq
				}
			}
		}
		if !rotated {
			break
		}
	}
	s := make([]float64, n)
	for j := range u {
		for _, v := range u[j] {
			s[j] = math.Hypot(s[j], v)
		}
	}
	for i := 1; i < n; i++ {
		for j := i; j > 0 && s[j] > s[j-1]; j-- {
			s[j], s[j-1] = s[j-1], s[j]
		}
	}
	return s
}

// rank returns the numerical rank of a with NumPy's default tolerance,
// s_max·max(m, n)·eps, and the 2-norm condition number s_max/s_min.
func rank(a [][]float64) (int, float64) {
	s := singularValues(a)
	if len(s) == 0 {
		return 0, math.Inf(1)
	}
	tol := s[0] * float64(max(len(a), len(s))) * eps
	r := 0
	for _, v := range s {
		if v > tol {
			r++
		}
	}
	return r, s[0] / s[len(s)-1]
}
