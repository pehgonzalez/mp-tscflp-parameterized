// mp_forest_dp.cpp -- single-product MP-TSCFLP via the forest dynamic program of the
// |J| + cost-profile theorem (Theorem 5 of the paper; two depot modes (s)/(f)).
//
// Input : PSC file (header nI nJ nK nL, then q, b/f, c, p/g, d) with nL = 1.
// Output: one CSV line  status,opt,rI,rK,D,modes_run,max_nodes,seconds
//
// Algorithm (all steps follow the proof of the theorem):
//  1. cap every capacity at D = sum_k q_k; drop customers with q_k = 0 (exact, Lemma 1 of the paper).
//  2. aggregate factories into r_I classes of identical cost rows (c_ij)_j and customers into
//     r_K classes of identical columns (d_jk)_j; class cost array psi_Omega(s) = cheapest
//     subset of the class with capacity >= s (0/1 knapsack, O(|Omega| D)).
//  3. guess for every depot one of the two modes of Theorem 5:
//     (s) saturated: depot arc deleted, net outflow -p_j at in_j and +p_j at out_j, g_j paid;
//     (f) free: depot arc kept with unit cost 0, bound p_j and charge g_j (paid only if the arc
//         is in the forest).  A mode vector is the set J^s of saturated depots (2^|J| sets);
//     there is no closed mode: a free depot whose arc stays outside the forest carries no flow.
//     Build the mode network N_{J^s} of the proof (variable nodes = factory classes, fixed nodes
//     = entry/exit nodes of ALL depots and the customer classes, r_I + r_K + 2|J| nodes) and
//     compute the minimum of val(Phi) over ALL forests Phi.
//     The minimum over forests is evaluated by a subset DP (rooted trees on node subsets,
//     then a partition DP over components) with the subtree-sum tables Pi_v of Eq. (6) and Lemma 11:
//     time O(3^N * N * D^2) per mode vector instead of enumerating the 2^|E| forests.
//  4. return mv = min over the 2^|J| sets J^s of (sum_{j in J^s} g_j + min_Phi val(Phi)).
// Pruning that is not in the proof (does not change the value): if sum_j p_j (after capping) < D
// no design is feasible and every mode vector is skipped (the same test for every J^s).
// Absent arcs (unit cost infinity): a NEGATIVE unit cost c_ij or d_jk in the PSC file marks an absent
// arc; the arc is not created, and the value -1 enters the profile of the row/column as the symbol
// infinity. With all costs >= 0 (every timed instance of Section 6) this changes nothing.
// Trace: if the environment variable MPDP_TRACE is set, every mode vector that is run is printed to
// stderr as  mode,<m_1..m_J with s/f>,<value incl. g of saturated depots or inf>  (stdout unchanged).
#include <bits/stdc++.h>
using namespace std;
typedef long long ll;
static const ll INF = (ll)1e15;

struct Node { bool var; vector<ll> K; ll net; };
struct Edge { int u, v; ll unit, ub, fixedc; };  // ub < 0 : unbounded
struct AdjE { int tail; ll unit, ub, fixedc; };

static chrono::steady_clock::time_point T0;
static double LIMIT = 1e18;
static double elapsed() { return chrono::duration<double>(chrono::steady_clock::now() - T0).count(); }
struct Timeout {};

static void minplus(const ll* a, const ll* b, ll* res, int cap) {
  for (int i = 0; i <= cap; i++) res[i] = INF;
  for (int i = 0; i <= cap; i++) {
    if (a[i] >= INF) continue;
    for (int j = 0; i + j <= cap; j++) {
      if (b[j] >= INF) continue;
      ll v = a[i] + b[j];
      if (v < res[i + j]) res[i + j] = v;
    }
  }
}

// minimum over forests of val(Phi); INF if none
static ll forest_dp(const vector<Node>& nodes, const vector<Edge>& edges, int cap) {
  int N = nodes.size(), W = cap + 1;
  vector<ll> fixnet(N, 0);
  for (int i = 0; i < N; i++) if (!nodes[i].var) fixnet[i] = nodes[i].net;
  vector<vector<vector<AdjE>>> adj(N, vector<vector<AdjE>>(N));
  vector<unsigned> nbr(N, 0);
  for (auto& e : edges) {
    adj[e.u][e.v].push_back({e.u, e.unit, e.ub, e.fixedc});
    adj[e.v][e.u].push_back({e.u, e.unit, e.ub, e.fixedc});
    nbr[e.u] |= 1u << e.v; nbr[e.v] |= 1u << e.u;
  }
  size_t FULL = (size_t)1 << N;
  vector<ll> fixS(FULL, 0);
  for (size_t S = 1; S < FULL; S++) fixS[S] = fixS[S & (S - 1)] + fixnet[__builtin_ctzll(S)];
  vector<char> conn(FULL, 0);
  for (size_t S = 1; S < FULL; S++) {
    unsigned reach = S & -S, prev = 0;
    while (reach != prev) {
      prev = reach;
      for (int i = 0; i < N; i++) if (reach >> i & 1) reach |= nbr[i] & S;
    }
    conn[S] = (reach == S);
  }
  vector<int> off(FULL * N, -1);
  vector<ll> pool;
  auto A = [&](size_t S, int r) -> const ll* { int o = off[S * N + r]; return o < 0 ? nullptr : &pool[(size_t)o * W]; };
  auto newA = [&](size_t S, int r) -> ll* {
    off[S * N + r] = pool.size() / W; pool.resize(pool.size() + W, INF);
    return &pool[(size_t)off[S * N + r] * W];
  };
  for (int i = 0; i < N; i++) {
    ll* a = newA((size_t)1 << i, i);
    if (nodes[i].var) { for (int s = 0; s < W && s < (int)nodes[i].K.size(); s++) a[s] = nodes[i].K[s]; }
    else a[0] = 0;
  }
  vector<ll> B(W), C(W), best(W);
  for (size_t S = 1; S < FULL; S++) {
    if ((S & (S - 1)) == 0 || !conn[S]) continue;
    if ((S & 255) == 0 && elapsed() > LIMIT) throw Timeout();
    for (int r = 0; r < N; r++) {
      if (!(S >> r & 1)) continue;
      size_t rest = S ^ ((size_t)1 << r), low = rest & (~rest + 1), rest2 = rest ^ low;
      bool have = false;
      size_t sub = rest2;
      while (true) {
        size_t Sp = sub | low, S1 = S ^ Sp;
        if (conn[Sp] && conn[S1] && (nbr[r] & Sp) && A(S1, r)) {
          const ll* AS1 = A(S1, r);
          for (int rp = 0; rp < N; rp++) {
            if (!(Sp >> rp & 1) || !(nbr[r] >> rp & 1)) continue;
            const ll* arr = A(Sp, rp);
            if (!arr) continue;
            for (int s = 0; s < W; s++) B[s] = INF;
            bool fin = false;
            for (auto& ae : adj[rp][r])
              for (int s = 0; s < W; s++) {
                if (arr[s] >= INF) continue;
                ll nu = s + fixS[Sp], flow = (ae.tail == rp) ? nu : -nu;
                if (flow < 0) continue;
                if (ae.ub >= 0 && flow > ae.ub) continue;
                ll v = arr[s] + ae.unit * flow + ae.fixedc;
                if (v < B[s]) { B[s] = v; fin = true; }
              }
            if (!fin) continue;
            minplus(AS1, B.data(), C.data(), cap);
            if (!have) { have = true; for (int s = 0; s < W; s++) best[s] = INF; }
            for (int s = 0; s < W; s++) if (C[s] < best[s]) best[s] = C[s];
          }
        }
        if (sub == 0) break;
        sub = (sub - 1) & rest2;
      }
      if (have) {
        bool any = false; for (int s = 0; s < W; s++) if (best[s] < INF) { any = true; break; }
        if (any) { ll* a = newA(S, r); for (int s = 0; s < W; s++) a[s] = best[s]; }
      }
    }
  }
  vector<ll> comp(FULL, INF);
  for (size_t S = 1; S < FULL; S++) {
    if (!conn[S]) continue;
    int r = __builtin_ctzll(S);
    const ll* a = A(S, r);
    if (!a) continue;
    ll s = -fixS[S];
    if (s >= 0 && s <= cap) comp[S] = a[s];
  }
  vector<ll> bp(FULL, INF); bp[0] = 0;
  for (size_t m = 1; m < FULL; m++) {
    size_t lowb = m & (~m + 1), rem = m ^ lowb, sub = rem;
    ll b = INF;
    while (true) {
      size_t T = sub | lowb;
      if (comp[T] < INF && bp[m ^ T] < INF) b = min(b, comp[T] + bp[m ^ T]);
      if (sub == 0) break;
      sub = (sub - 1) & rem;
    }
    bp[m] = b;
  }
  return bp[FULL - 1];
}

static vector<ll> class_cost(const vector<pair<ll, ll>>& items, int cap) {
  vector<ll> dp(cap + 1, INF); dp[0] = 0;
  for (auto& [f, b] : items) {
    if (b <= 0) continue;
    for (int s = cap; s >= 0; s--) {
      if (dp[s] >= INF) continue;
      int t = (int)min<ll>(cap, s + b);
      if (dp[s] + f < dp[t]) dp[t] = dp[s] + f;
    }
  }
  for (int s = cap - 1; s >= 0; s--) dp[s] = min(dp[s], dp[s + 1]);
  return dp;
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: mp_forest_dp inst.psc [time_limit_s]\n"); return 2; }
  if (argc > 2) LIMIT = atof(argv[2]);
  ifstream in(argv[1]); int nI, nJ, nK, nL; in >> nI >> nJ >> nK >> nL;
  if (nL != 1) { fprintf(stderr, "nL must be 1\n"); return 2; }
  vector<ll> q(nK), b(nI), f(nI), p(nJ), g(nJ);
  vector<vector<ll>> c(nI, vector<ll>(nJ)), d(nJ, vector<ll>(nK));
  for (auto& x : q) in >> x;
  for (int i = 0; i < nI; i++) in >> b[i] >> f[i];
  for (int i = 0; i < nI; i++) for (int j = 0; j < nJ; j++) in >> c[i][j];
  for (int j = 0; j < nJ; j++) in >> p[j] >> g[j];
  for (int j = 0; j < nJ; j++) for (int k = 0; k < nK; k++) in >> d[j][k];
  T0 = chrono::steady_clock::now();
  ll D = 0; for (ll x : q) D += x;
  if (D == 0) { printf("ok,0,0,0,0,0,0,0\n"); return 0; }
  for (auto& x : b) x = min(x, D);
  for (auto& x : p) x = min(x, D);
  map<vector<ll>, vector<int>> fcl, kcl;
  for (int i = 0; i < nI; i++) if (b[i] > 0) fcl[c[i]].push_back(i);
  for (int k = 0; k < nK; k++) if (q[k] > 0) { vector<ll> col(nJ); for (int j = 0; j < nJ; j++) col[j] = d[j][k]; kcl[col].push_back(k); }
  vector<vector<int>> fc, kc;
  for (auto& kv : fcl) fc.push_back(kv.second);
  for (auto& kv : kcl) kc.push_back(kv.second);
  int rI = fc.size(), rK = kc.size();
  vector<vector<ll>> psi;
  for (auto& mem : fc) { vector<pair<ll, ll>> it; for (int i : mem) it.push_back({f[i], b[i]}); psi.push_back(class_cost(it, D)); }
  const bool trace = getenv("MPDP_TRACE") != nullptr;
  ll best = INF; long modes_run = 0; int maxN = 0; string status = "ok";
  try {
    int total = 1 << nJ;  // the 2^|J| sets J^s
    for (int code = 0; code < total; code++) {
      vector<int> md(nJ); ll cap_open = 0;
      for (int j = 0; j < nJ; j++) { md[j] = (code >> j & 1) ? 1 : 2; cap_open += p[j]; }  // 1 sat (j in J^s), 2 free
      if (cap_open < D) continue;
      vector<Node> nodes; vector<Edge> edges; ll cst = 0;
      for (int a = 0; a < rI; a++) nodes.push_back({true, psi[a], 0});
      vector<int> inn(nJ, -1), out(nJ, -1);
      for (int j = 0; j < nJ; j++) {
        inn[j] = nodes.size(); nodes.push_back({false, {}, md[j] == 1 ? -p[j] : 0});
        out[j] = nodes.size(); nodes.push_back({false, {}, md[j] == 1 ? p[j] : 0});
        if (md[j] == 1) cst += g[j]; else edges.push_back({inn[j], out[j], 0, p[j], g[j]});
      }
      vector<int> kn;
      for (auto& mem : kc) { ll qs = 0; for (int k : mem) qs += q[k]; kn.push_back(nodes.size()); nodes.push_back({false, {}, -qs}); }
      for (int a = 0; a < rI; a++) for (int j = 0; j < nJ; j++) if (inn[j] >= 0) if (c[fc[a][0]][j] >= 0) edges.push_back({a, inn[j], c[fc[a][0]][j], -1, 0});
      for (int a = 0; a < rK; a++) for (int j = 0; j < nJ; j++) if (out[j] >= 0) if (d[j][kc[a][0]] >= 0) edges.push_back({out[j], kn[a], d[j][kc[a][0]], -1, 0});
      maxN = max<int>(maxN, nodes.size()); modes_run++;
      ll v = forest_dp(nodes, edges, (int)D);
      if (v < INF && v + cst < best) best = v + cst;
      if (trace) { string m; for (int j = 0; j < nJ; j++) m += "csf"[md[j]];
        fprintf(stderr, "mode,%s,%s\n", m.c_str(), v < INF ? to_string(v + cst).c_str() : "inf"); }
    }
  } catch (Timeout&) { status = "timeout"; }
  printf("%s,%s,%d,%d,%lld,%ld,%d,%.4f\n", status.c_str(), best >= INF ? "inf" : to_string(best).c_str(), rI, rK, D, modes_run, maxN, elapsed());
  return 0;
}
