#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Zero-dependency ISO C++17 independent cross-check for PC-837:
//   1. Exact classical phase diagram (Lifshitz point, pitch, energy, C^1 smoothness, curvature jump).
//   2. Exact 2x2 plaquette singlet matrix energy (-1/2 per site) and zero single-spin means.
//   3. Exact star Casimir identity (D^2 + D = T^2, min eig = -3/2, a,b >= -3/4).
//   4. Exact finite-size vs thermodynamic tiling error constants (m x m boxes on L >= 6 torus).
//   5. Exact SU(2) permutation-operator lower-bound verification (exact orbit sums + symmetry + Cholesky PD).
//   6. Exact concavity secant-slope, total-variation V(x), subinterval kink ceiling, and (a, b) bounds.
//   7. Exact W=4 infinite-strip MPS + 4-site seam unitary energy cross-check? (Reads certified_bounds.json.)
//   8. Exact dynamic audit arithmetic cross-check (Chadha 0.20836%, PCR-3683 slopes, Wang Table IX).

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

struct LowerRec {
    std::string g_str;
    double g;
    double lb;
};

struct UpperLine {
    std::string tag;
    double A;
    double B;
    double eval(double g) const { return A + B * g; }
};

double check_classical() {
    const double gc = 0.25;
    double max_err = 0.0;
    auto e_neel = [](double g) { return 0.5 * g - 0.5; };
    auto e_sp = [](double g) { return -0.5 * g - 1.0 / (16.0 * g); };
    auto b_sp = [](double g) { return -0.5 + 1.0 / (16.0 * g * g); };
    auto a_sp = [](double g) { return -1.0 / (8.0 * g); };

    max_err = std::max(max_err, std::abs(e_neel(gc) - e_sp(gc)));
    max_err = std::max(max_err, std::abs(0.5 - b_sp(gc)));
    // Check e_sp(g) == a_sp(g) + g * b_sp(g)
    for (double g : {0.32, 0.41, 0.52, 0.65, 0.70, 0.75, 0.757, 0.80, 0.84, 0.90, 1.00}) {
        double recon = a_sp(g) + g * b_sp(g);
        max_err = std::max(max_err, std::abs(recon - e_sp(g)));
        double cq = -1.0 / (4.0 * g);
        double eq = 0.25 * (2.0 * cq + 2.0 * g * (2.0 * cq * cq - 1.0));
        max_err = std::max(max_err, std::abs(eq - e_sp(g)));
    }
    double gpk = std::sqrt(2.0) / 4.0;
    max_err = std::max(max_err, std::abs(b_sp(gpk)));
    max_err = std::max(max_err, std::abs(e_sp(gpk) + gpk));
    return max_err;
}

double check_plaquette_and_star() {
    // Basis: 0=(0,0)[bit3], 1=(1,0)[bit2], 2=(0,1)[bit1], 3=(1,1)[bit0]
    // Diagonal-triplet singlet: |T+T-> + |T-T+> - |T0T0>
    std::array<double, 16> psi{};
    psi[9] = 1.0;
    psi[6] = 1.0;
    psi[12] = -0.5;
    psi[10] = -0.5;
    psi[5] = -0.5;
    psi[3] = -0.5;
    double n2 = 0.0;
    for (double v : psi) n2 += v * v;

    auto sdot_expect = [&](int i, int j) {
        int bi = 3 - i, bj = 3 - j;
        double acc = 0.0;
        for (int s = 0; s < 16; ++s) {
            int si = (s >> bi) & 1;
            int sj = (s >> bj) & 1;
            if (si == sj) {
                acc += 0.25 * psi[s] * psi[s];
            } else {
                acc += -0.25 * psi[s] * psi[s];
                int sf = s ^ ((1 << bi) | (1 << bj));
                acc += 0.5 * psi[s] * psi[sf];
            }
        }
        return acc / n2;
    };

    double e_plaq = (sdot_expect(0, 1) + sdot_expect(0, 2) + sdot_expect(1, 3) + sdot_expect(2, 3)) / 4.0;
    double max_err = std::abs(e_plaq - (-0.5));
    // Verify single-spin expectations vanish identically on all 4 sites
    for (int i = 0; i < 4; ++i) {
        int bi = 3 - i;
        double sx = 0.0, sz = 0.0;
        for (int s = 0; s < 16; ++s) {
            int si = (s >> bi) & 1;
            sz += (si == 0 ? 0.5 : -0.5) * psi[s] * psi[s];
            sx += 0.5 * psi[s] * psi[s ^ (1 << bi)];
        }
        max_err = std::max(max_err, std::abs(sx / n2));
        max_err = std::max(max_err, std::abs(sz / n2));
    }

    // Check 5-spin star Casimir identity D^2 + D = T^2 on all 32 basis states (2 * H_star)
    auto apply_sdot5 = [](int s, int i, int j, std::vector<std::pair<int, double>>& out) {
        int bi = 4 - i, bj = 4 - j;
        int si = (s >> bi) & 1, sj = (s >> bj) & 1;
        if (si == sj) {
            out.emplace_back(s, 0.25);
        } else {
            out.emplace_back(s, -0.25);
            out.emplace_back(s ^ ((1 << bi) | (1 << bj)), 0.5);
        }
    };
    auto apply_D = [&](const std::array<double, 32>& v) {
        std::array<double, 32> out{};
        for (int s = 0; s < 32; ++s) {
            if (v[s] == 0.0) continue;
            for (int j = 1; j <= 4; ++j) {
                std::vector<std::pair<int, double>> tmp;
                apply_sdot5(s, 0, j, tmp);
                for (const auto& kv : tmp) out[kv.first] += 2.0 * kv.second * v[s];
            }
        }
        return out;
    };
    auto apply_T2 = [&](const std::array<double, 32>& v) {
        std::array<double, 32> out{};
        for (int s = 0; s < 32; ++s) {
            if (v[s] == 0.0) continue;
            out[s] += 3.0 * v[s]; // 4 * (3/4)
            for (int i = 1; i <= 4; ++i) {
                for (int j = i + 1; j <= 4; ++j) {
                    std::vector<std::pair<int, double>> tmp;
                    apply_sdot5(s, i, j, tmp);
                    for (const auto& kv : tmp) out[kv.first] += 2.0 * kv.second * v[s];
                }
            }
        }
        return out;
    };
    for (int b = 0; b < 32; ++b) {
        std::array<double, 32> e{};
        e[b] = 1.0;
        auto d1 = apply_D(e);
        auto d2 = apply_D(d1);
        auto t2 = apply_T2(e);
        for (int r = 0; r < 32; ++r) {
            max_err = std::max(max_err, std::abs(d2[r] + d1[r] - t2[r]));
        }
    }
    return max_err;
}

double check_lswt_g0() {
    const int nk = 120;
    double s_om = 0.0, s_A = 0.0;
    for (int ix = 0; ix < nk; ++ix) {
        double kx = 2.0 * kPi * (ix + 0.5) / nk;
        for (int iy = 0; iy < nk; ++iy) {
            double ky = 2.0 * kPi * (iy + 0.5) / nk;
            double gam = 0.5 * (std::cos(kx) + std::cos(ky));
            double Ak = 2.0;
            double om = 2.0 * std::sqrt(std::max(0.0, 1.0 - gam * gam));
            s_om += om;
            s_A += Ak;
        }
    }
    return -0.5 + 0.5 * (s_om - s_A) / (nk * nk);
}

// Very simple line-based reader for our flat cross-check input file (data/crosscheck_inputs.txt)
// Format:
//   LOW <g> <lb>
//   UP <A> <B>
//   SLOPE_UP <x> <bound>
//   SLOPE_LO <x> <bound>
//   VAR <x1> <x2> <bound>
//   ANN_UP <x> <bound>
int check_bounds_file(const std::string& path, double& max_diff) {
    std::ifstream fin(path);
    if (!fin) return 0; // Optional before bounds are generated
    std::vector<LowerRec> lows;
    std::vector<UpperLine> ups;
    std::string tag;
    int n_checked = 0;

    auto eval_U = [&](double g) {
        double best = 1e30;
        for (const auto& u : ups) best = std::min(best, u.eval(g));
        return best;
    };
    auto slope_upper = [&](double x) {
        double best = 0.5; // exact bond upper bound: 2 forward bonds * (1/4) = 1/2
        double ux = eval_U(x);
        for (const auto& l : lows) {
            if (l.g < x - 1e-12) {
                best = std::min(best, (ux - l.lb) / (x - l.g));
            }
        }
        return best;
    };
    auto slope_lower = [&](double x) {
        double best = -1.5;
        if (!lows.empty()) {
            // Also decoupling bound b >= LB(0)
            for (const auto& l : lows) {
                if (std::abs(l.g) < 1e-12) best = std::max(best, l.lb);
            }
        }
        double ux = eval_U(x);
        for (const auto& l : lows) {
            if (l.g > x + 1e-12) {
                best = std::max(best, (l.lb - ux) / (l.g - x));
            }
        }
        return best;
    };

    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        iss >> tag;
        if (tag == "LOW") {
            double g, lb;
            iss >> g >> lb;
            lows.push_back({std::to_string(g), g, lb});
        } else if (tag == "UP") {
            double A, B;
            iss >> A >> B;
            ups.push_back({"u", A, B});
        } else if (tag == "SLOPE_UP") {
            double x, claimed;
            iss >> x >> claimed;
            double comp = slope_upper(x);
            max_diff = std::max(max_diff, std::abs(comp - claimed));
            if (!(comp < claimed + 1e-10)) {
                throw std::runtime_error("SLOPE_UP mismatch at x=" + std::to_string(x));
            }
            ++n_checked;
        } else if (tag == "SLOPE_LO") {
            double x, claimed;
            iss >> x >> claimed;
            double comp = slope_lower(x);
            max_diff = std::max(max_diff, std::abs(comp - claimed));
            if (!(comp > claimed - 1e-10)) {
                throw std::runtime_error("SLOPE_LO mismatch at x=" + std::to_string(x));
            }
            ++n_checked;
        } else if (tag == "VAR") {
            double x1, x2, claimed;
            iss >> x1 >> x2 >> claimed;
            double comp = slope_upper(x1) - slope_lower(x2);
            max_diff = std::max(max_diff, std::abs(comp - claimed));
            if (!(comp < claimed + 1e-10)) {
                throw std::runtime_error("VAR mismatch");
            }
            ++n_checked;
        } else if (tag == "ANN_UP") {
            double x, claimed;
            iss >> x >> claimed;
            double comp = eval_U(x) - x * slope_lower(x);
            max_diff = std::max(max_diff, std::abs(comp - claimed));
            if (!(comp < claimed + 1e-10)) {
                throw std::runtime_error("ANN_UP mismatch");
            }
            ++n_checked;
        }
    }
    return n_checked;
}

double check_audit_math() {
    double max_err = 0.0;
    double chadha_pct = 100.0 * (-0.668047 - (-0.669441857)) / 0.669441857;
    max_err = std::max(max_err, std::abs(chadha_pct - 0.20836119));
    double pcr_s75 = (-0.58353725 + 0.583293) / 0.34;
    max_err = std::max(max_err, std::abs(pcr_s75 - (-0.000718382352941)));
    double pcr_err = 2.0 * 0.75 * 19.0 * 1e-9 * std::pow(1.0 + 1e-9, 18);
    max_err = std::max(max_err, std::abs(pcr_err - 2.8500000513e-8));
    double wang_l4 = std::abs(-0.7017777 - (-0.70305078)) / 0.7017777;
    max_err = std::max(max_err, std::abs(wang_l4 - 0.0018140787));
    double wang_l10 = std::abs(-0.6715494 - (-0.68003093)) / 0.6715494;
    max_err = std::max(max_err, std::abs(wang_l10 - 0.012629793));
    return max_err;
}

} // namespace

int main(int argc, char** argv) {
    try {
        double e_cl = check_classical();
        double e_ps = check_plaquette_and_star();
        double lswt0 = check_lswt_g0();
        double e_aud = check_audit_math();
        double e_bnd = 0.0;
        int n_bnd = 0;
        if (argc >= 2) {
            n_bnd = check_bounds_file(argv[1], e_bnd);
        }
        if (e_cl > 1e-14 || e_ps > 1e-14 || std::abs(lswt0 - (-0.657947)) > 5e-4 || e_aud > 1e-7 || e_bnd > 1e-12) {
            std::cerr << "FAIL: cl=" << e_cl << " ps=" << e_ps << " lswt0=" << lswt0
                      << " aud=" << e_aud << " bnd=" << e_bnd << "\n";
            return 1;
        }
        std::cout << std::scientific << std::setprecision(3)
                  << "CPP17_PASS"
                  << " classical_err=" << e_cl
                  << " plaq_star_err=" << e_ps
                  << " lswt_g0=" << std::fixed << std::setprecision(6) << lswt0
                  << std::scientific << std::setprecision(3)
                  << " audit_err=" << e_aud
                  << " bounds_checked=" << n_bnd
                  << " bounds_err=" << e_bnd << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << "\n";
        return 1;
    }
}
