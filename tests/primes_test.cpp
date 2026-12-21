// Host test: Primes::isPrime agrees with plain trial division, including past the sieve's fast-path bound.
#include "Primes.h"
#include <iostream>
#include <random>

static bool slowIsPrime(u64 n) {
  if (n < 2) { return false; }
  if (n % 2 == 0) { return n == 2; }
  for (u64 p = 3; p <= n / p; p += 2) {
    if (n % p == 0) { return false; }
  }
  return true;
}

int main() {
  Primes primes;
  int failures = 0;
  auto check = [&](u64 n) {
    if (primes.isPrime(n) != slowIsPrime(n)) {
      std::cerr << "FAIL: isPrime(" << n << ") = " << primes.isPrime(n) << "\n";
      ++failures;
    }
  };

  for (u64 n = 0; n < 200000; ++n) { check(n); }
  // The sieve's largest prime is 99991; 99991^2 = 9998200081 is the fast path's bound.
  for (u64 n = 9998200081ull - 2000; n < 9998200081ull + 2000; ++n) { check(n); }
  std::mt19937_64 rng{12345};
  for (int i = 0; i < 2000; ++i) { check(9990000000ull + rng() % 20000000ull); }
  for (u64 n : {9999999967ull, 9999999943ull, 10000000019ull, 99991ull * 99991ull, 99991ull * 100003ull, 100003ull * 100003ull}) {
    check(n);
  }

  if (failures) { std::cerr << failures << " primes test(s) failed\n"; return 1; }
  std::cout << "primes: OK\n";
  return 0;
}
