# Adapted from laurilehtinen's open-math-agents PR #244944.
# Source and MPS data: commit 89b969f6c2584c0544477fa3b3edd348be5f82a1.
# This version permits exact dyadic scaling and exact integer leaf fallback.
"""
Rigorous Certified Lower Bound for the 1D Basic Contact Process Critical Rate lambda_c.

Method:
  Width-W filled-left-tail right-edge Markov process (2^{W-1} states) stochastically
  dominating the true right edge of the basic 1D contact process on Z (rate-1 recovery,
  rate-lambda infection per occupied neighbor).

  Certifies rigorously across ALL 2^{W-1} states that the exact generator applied to
  r + H_MPS satisfies:
      (L_lambda(r + H_MPS))(w) < 0   for every w in {0, 1}^{W-1},
  implying strictly negative asymptotic right-edge speed alpha(lambda) < 0, extinction
  rho(lambda) = 0, and hence lambda_c >= lambda.

Verification architecture (100% rigorous, zero SVD, zero scipy):
  1. Exact dyadic-rational MPS cores H^{(i)} = C^{(i)} * 2^{-s_i} (int32, exact in float64)
     and exact rational lambda = p_lam / q_lam.
  2. Exact zero-truncation direct-sum interval drift MPS on each sector S_{k*} (k* = 1..W),
     combining constant drift, right-birth shift, left-death shift, and exact 4-wire MPO
     with exact power-of-2 Jordan similarity S = diag(1, 2^-4, 2^-4, 2^-8); boundary and
     shift contractions evaluated in 40-digit mpmath.iv interval arithmetic.
  3. Exact 7-bit tail enumeration -> correlation-preconditioned base ellipsoid P_{i_base},
     certified SPD via Higham/Gershgorin Z P Z^T >= lam_min I, exact Mahalanobis check
     on all <=128 tail deviations, and Cauchy-Schwarz + weighted AM-GM tail-error absorption
     (also certified SPD via Gershgorin).
  4. Backward inductive outer-ellipsoid certification from i_base - 1 down to 0:
     P_i >= w_c * c_b c_b^T + w_q * M_b P_{i+1} M_b^T (for each allowed bit b in B_i),
     with all matrix-product and interval-perturbation errors enclosed entrywise via Higham
     Theorem 3.1 and weighted AM-GM diagonal bounds, and every SPD inequality certified by
     exact Gershgorin bounds on Z S Z^T.
  5. Outward-rounded Euclidean-ball branch-and-bound using certified spectral-norm bounds
     ||M_b||_2 <= sig_b proving L . R_bar + sqrt(L^T P L) < 0 on every pruned branch and
     exact leaf negativity at i_base.

Upper endpoint 971/500 = 1.942 is Liggett (Ann. Probab. 23, 1995), explicitly permitted
by the problem specification for one-sided lower-bound certificates.
"""
import base64
import json
import math
import struct
import sys
import time
import zlib
from fractions import Fraction

import mpmath as mp
import numpy as np

# === Embedded exact dyadic MPS potential certificate ===
W_WIDTH = 40
LAM_NUM = 15957
LAM_DEN = 10000
SCALE = Fraction(8381799, 8388608)
UPPER_STR = "971/500"
TAIL_EXACT_BITS = 7
CORE_META = [[1,2,29],[2,4,29],[4,8,29],[8,16,29],[16,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,20,29],[20,16,29],[16,8,29],[8,4,29],[4,2,29],[2,1,9]]  # list of [rl, rr, shift]
CORES_ZLIB_B64 = (
    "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"
    "G+a++btpDUPHbqIGrfxVsN2GZJ6MWMu8580SnTqnzSTmlOLO5RHEjlAG3RMWQNXF7RD+fCtW7HhIfzG4CTkxrSLl4z54ds8a"
    "WHNpHt07bomC58crPF2X+r8ZMoMc+beZsGuPAa2Z5EVMN3DBR31fFK3rFoE86+f2zmPwlwsP9B/xmfRTMkTH3zOdG6eMIbwL"
    "3AedYjVFF7qeM7uvnqNVlloqps6Qkbl8diXZVDEB1uZ7IYZeE92fHjN08yGfGmn4Q2Yyy2cK3whxsv44KI6KZEx7s2GFUmqX"
    "ys3RMoUGWpLcjxd4zm8M+Nm9m2HV4dtkaudnAXN8cm/db22heNcRbl+xkPKIs6WWJzpiXXuuoLaDjR+tBJxc/RtNtspChk8y"
    "o2D6jJSRfd7r5N1DB7ilYmLTdHpxyFdmtH6c6ukrR/jON5PJ+DMdRLjaYSrt5E+Z0m9zuZPKJ1MDPUXialUWC+nSqFM0Eq6f"
    "bUK3/euwc7UhMA95kh/XHnNfvXzLeNc/pXttlLk2Cvmy268aDrlv+Uj7tDCCkxf7oOTkPWLSlx+imlG3umuqciGK5QuauSx+"
    "MRCg6euzMFPhML4/3i2eFMPlpGzo6Vk9lSKirz+QlNgYIs8nVXg1qkTsdOcu/9gWAccy7BhToR2lPI8+icLfSbR/8ndBJRvg"
    "/htLQJUSjT0Vx8EkOQ5NJ36TtJT9JPep6vcWbRqiHikuppu0lDjWB0yYojn+kq3P7/LTTX7JXJltTSxszBn4eH+hrPnsR+KM"
    "1I+kNF4mvEM8eJad47ZvuIPFA1fseYyN0ji8nGBBhPgxf/OuzqBUZTUxfe42Jk5cIPHTc2DadU25w3w3cJrnecnqP63lfw3O"
    "knSv8JOVXpC9tAmA4wFgr2oDR598wz3To4ntOlsYK7N84sJPL0H5znccYexheHz1F7yu2UP3iHeIPe+/U3jhsVRZdtU3wTTP"
    "fZLB2k305qvzB6T6ECr9iD7XWUw0+i/GZ8rBd7SC47WWbBxKp6esqsLzM83aPsiF4/pri5nIn+Fwyv+0+L1xK9y4FsNpXt8K"
    "9/+YCJ5qfKX73bLpTdLa94OI03+ycegqCa63hvC40W4YUbIXF9HKzPn3isRqfc+OETYy+PleEFMyKwFf6jqJ5rpm0q72Izkz"
    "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"
    "zGZMDPhKr594pO2X87ABq4CYrvSScG72pK/yM07eJOuLi7m7rzrB4us/yE2lA+DsUco9sHITXbQ6lZNEW/FS5MdysnNWUEs/"
    "baGXnpxCeCTrgIX2SmmCOLNrc8Sl3ulj9VR4Jf280M2r6NrKqf2jbDsHNX/EkIs2LaMyV7mQ0p0hTFLnasLCc0A0/MRTyejc"
    "vfRuwwRujoUZ2bW7lvFnV9z2S/2okDaXcezL7h3/WFGav+D9gGdNTauvIIkxP/aEv3dEBnxseilXeuzr4JSNTgPB8t8kV52W"
    "wMoEeWJItTZ8EO9mZj5uxSG8OxDYwqChzwUQDn/LeBv86N3kbS/03rJxcNZVMZ47cFNda5ocZ8Pn06Lf/OCBFB1Nzr1x2zFS"
    "bVCuccwKYZEcD8HyIT2pmkB7L3Vipkkrs+gvg9yDybjs/SLwd4yA+msXu5wHlOGznsvg5adS8dSkyZyl/PvknwBBS/aFh4KI"
    "9RqUmTtycq0SqLL/7Oi6qMVUxQvk5KsLKbXRmmCmQ8DbyCmgGJQEj8L1wF3NkvZ8tJOoeu0snX30Lu0Q0AGx0+fQseOmKU6e"
    "uVPtQN42LJtzVumdLOd7Qq9kdpAPafe6kBkx4QhSI3p7HrMO7uwoVtPslIPNja/pJe/OEYq1l9teu38nIoyVRbMpC0nYqQDC"
    "fRVN7YEG2sjoveK9oT8w4jSfPL72FtY9PczLuEPxrkx8OzCt6RPtxDq4Nf5iXN5lAec7DzHp50XwOfZxh7PzB+HNr7n0+H1C"
    "/t/kA7xFr2qIq9paCmWcYMYrtFL8cZbvQGzQSu7OKi8qcK0V7bnKS2jaTREhrHFukCNhfsIvvHLqHvbZfWHWvD1J/lxt0zNi"
    "szpjNjqJ1lu4CPZZhGLZ1NPQ71GiGZjhzOQ91uRMHjeTu/WzDhF9LFG8dU6g8OTTn/CR9WnrfCjMTxsJ+fo/8a3XfFTQ8CZy"
    "NS5LXPJHC9YFrqENpALMvODMPROtrxi1/gl3YFcgEexWO3jr4hXSbrwf38pVnat0UJ1UVg5VMWFZo7sPYMmHXhyxKRF0dztj"
    "aXEk9ezoIY5qlnnv+QRP0P+xQzrJzY3JGryHcpkt4uo/J/l7wkv4+54U4hq9fIXc1uWiEa9WKlkOe0umsHqG85cdK9YAup87"
    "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"
    "QG5vrP6nB2U1SQNYXsplJ6JuIcB5dsAfzJbi6AWdOCe2E41MJkBmmil0eQtg6GAMxEtXwxnPDYThxy/Mh/Fi/DZ/CXF5pgOU"
    "zDXlz+np0fYM+y2Mz900EPalQm7K/vFC8fCbeEs8nCIb01B7Za7w2KY8WPHMlX68v5IMth+BVrNt0KxJjVzJBHIWXdYlCjUz"
    "6WUvX9DDI69TtWJ37ZEFNwe+zRoqP3/Hw/5FQ2sHb5+KgZ37gLvE1gSOmVoNCt/PwpUdGeSo8RPorEftsKwmH2qL6+ml2y9Q"
    "haHNzNoKVzJt+Qzy4l4/jlzDU7yqcaCxYmUU5513HJnSvVEQsm0xuaxBFW9/NcZ++Z3yV87aEvv7POnw0nec2nELAJ+uYx5v"
    "7CBfj0Fu/1SSLPC+TUUa6dDJGSek+8ATpn042/f+RXH3112jVB9U7RCvSNo9QIjVpAnpCXzmMzVYO+EaVUnxOV2bQTr37lH6"
    "YFA7GVXtjEGbOiW0hSttuqCCLLtXRY5za+QONdaEIelVtGHC9TbHmqT+gG7v7rrqaG76qniF57e7ySqPadzcnxRO6/cjF2/f"
    "TUxfncKt1FlCW5j85XxbPJ+ncl2Os93ImHrrFcb8+KBPO5q14ubsA9KFDde7sr0d+xyLx6l0X7zL26PTTI29kdU3Qmor6j3G"
    "4XSNrqCu/mH974siRimnmnhnkCWKdFosuTFBldk9NY1rvpZHvD28j7w2HnGyQg9ektgxb0K29LrMVZYuORw0eHe5XNuo0eeZ"
    "pS0vhesMj0KS3yg5rg0tNvTe2r+wqEhy9Ms4WM/kEJXZ2bhLsJBxKbsOXntimfnVAFMdz0NzaiHTvdyy78H2eKGn2XTR9O5t"
    "+KutTP2cqTxZracuuu8WN8AsMyI/GpjBDfEs+RWeq4SzTc4xRf0/KL8fV9Dv6FBYcv8auUQEEHHyHgpfroTzVV7g0/6hq1Xo"
    "Drz7JqK6Mkqsb1/HOTXhPXm9Ne6v7/gBvvrjLfT4G6q86zUbWQ7/Ta0XRlGaL7dzV3+ZRC97Y0Qv4CNWGU2G5ppHULI8FIy1"
    "6qmVrqWEyp9g6X0vfTom1JaIsFWhS+5+ULB6mqkifvqcSIyzVuEYnIMtLeXiDJEvqbF4Ay3f19D3WilTIGbt/ANlBq2mK8CJ"
    "gsv0+me/iBM1im1vv30kGOFp0eHRcyV9ZzqJXdtvUZ2WevQm0QEFaq88Ho8Xcr6p/WJqnJv5R1X+civbXQfzp6VJ5nYjas8V"
    "4/u7Y0DOYz8zu0ePmOS/v6N/2g+h1ZyhzOpJ8nz3L0+40RF6pOjzG4WGECc0vSiRkrXf+2fvecbt6tOlqIBK+lHyef4tp3yu"
    "sewuvzEJNmo/cUDxEH5X+cP0LltKBjpKukd1WTKx0aPoWQJjwigmAlOVCtHiZ65mj30cNXZ0Mscx9Be3NcmJmGY0RZx4hOYm"
    "HFHn32fZwESeQosEU4h1+YOvHs/EdbrxxC/5FZKYbTMFSy0Z6vKJP8yV6aUc14tVCvy+RbyV+b6ks/rfwZv+3aTbjdFCexcl"
    "3oUWJUUHdUfRJzGikpgd444ebCxIAF++HS7YeImS9BpzWu2Deo2LavDlxg1Sl3AdplTjB+4JHRT/4O/iN75TEgxxew6PznvI"
    "u483HXy35a78t5wJwvl8gPlVAObrEY8+Ow1PR63GNV9j6RlHU0nKktP3OjWXLHMrldATX3IjmoBYLP+V2Mn/wI8CBfmre8qI"
    "duGZnnUvZ5PNoz+QCS7B4p+yfC2piMlsm3Vvs/HtMi9Y4d9KW01XpU1rSWLlvSNtBxVvEo9PTWReUZt58zepi249acf7FzaQ"
    "qd8K+T7bKXpCtFtP450A6V3nmn4z2V7iXQCpNo17Y4Ng7LJMNDn+l8goq6cVL2/HwlX3xTWGBwmrhKs4RpLBbzqwipp/tEaS"
    "YrhDrr97osr9ytPS1+J2xVLHI6TnXBe+tyx+lXXC5zcQsPpUG0qvEvD0/mxoMrmARy3nUd9aqhDk+ltshaexuDgYeE2OGCWy"
    "pv4aEUzYQAx5zLaVv/XibkHvaUPsWrCKktXD2PsN0eQYywfJPRiwDsB7y0wYZZqGF5NVaMa9AK92fWob/fgwnSgqxSG19cSf"
    "wHHUn/DF4gQqnPz+zEOs7ntE/H2SFfHq8UsmUMZ/rxCLzjP48LUWuC+aDFX7FeC5NoVr+E9Q6145jr+0DwOqfQe7LAOZGXEt"
    "cOL+RObUviSYpHSYyGzM45a8c5cKttXxXj8vE8j0VvYsln98CUhzHMCFY7rw1w8G5c9fwdlaZRjb0Iqe6UeZGjcS3nWkEwFW"
    "hbB15GuoSDSAlHPuIL4oD5qRebi1aDh5/pUnI8v1/6WJ9bW6iJNcpUj2KMOcKRrwNXca6FnYoe8tV/g0Tghz1A+QhhPOitZ2"
    "6uOa/K282TtsmOvvTnCODNUGetdI7rR75lJnr4XUb7Z/SSoAG6cQ4PNdFYrGjQZrn+lwZ0EjVN/4iKYH6iGkOQ+SD7+l04Jt"
    "BgY7b+FElzucepMntI6/FTFe6ziEa3XSnrmBGPS1hvNBxuOqAImfEXu2K4LoTyfOGPYMZ6+4DTtjjKCK68G8fRYEq8zmIFd8"
    "iJzjWtSX/l8cmBTtp+pfFRDL917mN2kmwhlzU66nSgpjxb6vCcsDekdZdtnThm/DVcBydQBMHK0AzZ/GQJfiPNRujmBcX0Uz"
    "SjVDmLXRlyidB/EQ2uTNjcjby1lhOgqOpV3AJ+q61LJmPzkZj09m9cZ5dmCG2QjgwxkGNbwU4alnBZ6VZMHUd8sxpOUdlTDh"
    "Bfz8EcfP00dM0/3cM5jXQr4SjRCR8z9SMw7eIGyzfopaB9JImV7Yw+o3w0kAmxcIYb+1Dlik5mOlmhlcSE6Fvc9fMF3rU2nn"
    "XpK5caqP92KSA23Ut7DH410tcbT2jvjkFZpIsT9NzY91Eh+8N4Qvu/vyhYWsWSxH7hlHQvlcBpV7mlG/iNWV5k/h+HxdGGI+"
    "QP8s2YO6tovp3luB5PAnfHKLm0XftM3G3Dl2WlR+rD9xyJUvva+yg5TtteezbGXPtndwEKBJj8ZvLANOW6wAf/ash9Oj4+Bn"
    "ij9j7X8Mw3bQ1PnT5sT1YJqY8t2+r/p2FlH00Zd4rZsqtbm/nLbbbCjDcZCN8STWDjZrIpLF7NxeKkHiEh/Iw9pwarcqqNhW"
    "Y9BwPVAUKRCv8lrQzfYoVbVGj0N96e6dZedKr7hmRxZLVwmtpjT8u+8jq1kpEQD4n0VUHEahyxMV2C00h1YhhXvnvGLfVxua"
    "Y+zB67wzGO76Dyy3VdEZtcc5rfOLe+aeuwNzP2nR++fZ8OVWLBCT/9sfPyQEGG1LwBkjAPE9Al4++4oTFTVhimsVvjNMA+mn"
    "QaBu1IDNk3WExngBZFqVU1VNx0BcW935rHUjngyz4T6PXPIvv5Rsv+QEO2eOvmJwK6s/CpsYPPhVC8Zvz0D9X1woMnyBLnPU"
    "Ydjlk5ipMBHC9RaCbQmN4r8TiQfjP0jPFaejE8uF5U90SJlekOVAcGX1pcSTwQvsAmTRGja5jYHzd63giqkVOGzZCZ1eVrik"
    "0xQUxP0g13ga1bn7mNFZf/Gyj1AydZlZj+a3bVjsPoWRDUg720kjHVa/kQREJiIGn+WC7ZtunLWyAg8FVOIyB3fcolaBa6O3"
    "wO66KKh4mIgVuWZAznWDn/950Ou3vWF4XyKJ77o/Gdn328D2URan12kI8O4eO79vi5Ey6Ue9XxJkZsyBLzVa8MztDbxbuAC4"
    "t5Sg8poBOJmS2PlWEwIbtpCHGt4xKkpvJdSbE2Lmf/EfI9hflFkNZ78c8dMZPpxqEsCyFxzQ4TRieHI39vs044ufATAlZAw+"
    "Pj0Hp3QH4DQTHdLIZRAw9ykG7Mqh1C+E/Zt/sjNHE1mOuEOIjqx/5w3jQp5QAPccuVBzphnJz2IMG/cYQespRn56gUu17uKd"
    "uv3MboMzxOJmDWAOxhEP986ivj9PlYULwR1ZzhH2xYdVIM49zKDSRMQgP3V4bSvGTlZbR60ZAb57f6Cfqjk8y1XHMcYX0eFY"
    "D1P4VJH8ZDKGaKghcUUhUCmtcvzU3L/aKxdIBu5lhMgVF37u70xuHCSuGUPovA/UcTd7SE42GqQmX8EfOZEcPOBKP7v1CzIW"
    "j4DzEdaMkpYnZ97hMCJuwIb0eUGQ3f1PScurC7Qv1YfJPd+rO7Cx9oL89WFyQqW1T3Gow1xO5uybaBHVLPQL8wWzwIPUnfgn"
    "ZKaeFlpt+ouNJtXEPOIR9fblGYbpLKLX+zJ0k9U8OqXPFa5jaKOXSwinKFCX4+FTKthXGEHWJJvBfxtngdXW8fJ7hGkw4YQr"
    "NUEjm7NvthysuoJMyOtTZLymnbR/bhx9c/RnqmjIPvpYwH7K80UGPoho6vObsa97jFmJisXHBaLC2g0Dmww/8lJ+vhEXPFgl"
    "ctWiqW9vHbgZX9okR8smMxOeZJLNKYm4ky7iuq5x49xfnkla6C8iHfWrOWZqnZjwuoK+Fvq2bdkY1f6hqk49y5rPcx+fu9a7"
    "p7yCSt9xjJOz7RYGu6wmZukuJ3OW5nCmB+6k0vV43IMqAZI9PzZRDm02lJPRYab88Tn6y1Y1KM5Jlk7pO9JllN3ftzTRQ2UK"
    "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"
)

# === IEEE-754 binary64 outward-rounding constants (Higham 2002, Theorem 3.1) ===
U_EPS = 2.0 ** -53        # IEEE-754 binary64 unit roundoff (~1.110223e-16)
ETA_UF = 1e-290           # strictly exceeds k * 2^{-1074} subnormal underflow
SAFETY = 1.0 + 1e-10      # >50x headroom above N*u for sums of up to 15,000 nonnegative floats


def load_exact_int_cores():
    """Decode embedded int32 MPS cores and exact per-core dyadic shifts."""
    raw = zlib.decompress(base64.b64decode(CORES_ZLIB_B64.encode("ascii")))
    offset = 0
    int_cores = []
    shifts = []
    for rl, rr, sh in CORE_META:
        cnt = rl * 2 * rr
        nbytes = cnt * 4
        arr = np.frombuffer(raw, dtype="<i4", count=cnt, offset=offset).astype(np.int64)
        offset += nbytes
        int_cores.append(arr.reshape(rl, 2, rr))
        shifts.append(int(sh))
    if offset != len(raw):
        raise ValueError("Certificate payload length mismatch.")
    return int_cores, shifts


def rad_matmul(A, B):
    """Rigorous entrywise upper bound on |fl(A @ B) - A @ B| (Higham Thm 3.1)."""
    k = A.shape[1]
    return (1.1 * k * U_EPS) * (np.abs(A) @ np.abs(B)) + ETA_UF


def rad_matvec(A, x):
    """Rigorous entrywise upper bound on |fl(A @ x) - A @ x|."""
    k = A.shape[1]
    return (1.1 * k * U_EPS) * (np.abs(A) @ np.abs(x)) + ETA_UF


def rad_vecmat(x, A):
    """Rigorous entrywise upper bound on |fl(x @ A) - x @ A|."""
    k = A.shape[0]
    return (1.1 * k * U_EPS) * (np.abs(x) @ np.abs(A)) + ETA_UF


def rad_dot(x, y):
    """Rigorous scalar upper bound on |fl(x @ y) - x @ y|."""
    k = len(x)
    return float((1.1 * k * U_EPS) * float(np.abs(x) @ np.abs(y)) + ETA_UF)


def frob_hi(A):
    """Rigorous upper bound on ||A||_F (hence also >= ||A||_2)."""
    s = float(np.sum(A * A))
    if not math.isfinite(s) or s < 0:
        raise ArithmeticError("Invalid squared norm")
    return SAFETY * math.sqrt(s) + ETA_UF


def vec2_hi(v):
    """Rigorous upper bound on ||v||_2."""
    s = float(v @ v)
    if not math.isfinite(s) or s < 0:
        raise ArithmeticError("Invalid squared norm")
    return SAFETY * math.sqrt(s) + ETA_UF


def diag_error_bound(err_mat, lam_diag=None):
    """
    Exact weighted AM-GM Gershgorin diagonal bound for any symmetric E with |E[r,c]| <= err_mat[r,c]:
      |x_r| |x_c| <= 0.5 * ((w_c / w_r) x_r^2 + (w_r / w_c) x_c^2)
      => E <= diag(d_r)  where  d_r = (1 / w_r) * sum_c err_mat_sym[r, c] * w_c.
    Holds identically for ANY positive vector w > 0.
    """
    E_sym = 0.5 * (err_mat + err_mat.T)
    if lam_diag is None:
        return SAFETY * np.sum(E_sym, axis=1) + ETA_UF
    mx_l = max(float(np.max(lam_diag)), 1e-30)
    w = np.sqrt(np.maximum(lam_diag, 1e-10 * mx_l))
    return SAFETY * ((E_sym @ w) / w) + ETA_UF


def certify_spd_gershgorin(S, Z=None):
    """
    Rigorous proof that exact bit-symmetric float64 matrix S is strictly SPD
    with Z S Z^T >= lam_min * I (lam_min > 0).
    Returns (ok, lam_min, Z).
    """
    if not np.array_equal(S, S.T):
        raise ValueError("Non-symmetric matrix passed to certify_spd_gershgorin.")
    d = S.shape[0]
    if Z is None:
        dg = np.diag(S)
        if np.any(dg <= 0.0):
            return False, -1.0, None
        inv_sd = 1.0 / np.sqrt(dg)
        S_corr = (inv_sd[:, None] * S) * inv_sd[None, :]
        S_corr = 0.5 * (S_corr + S_corr.T)
        try:
            L = np.linalg.cholesky(S_corr)
            Z_corr = np.linalg.solve(L, np.eye(d))
            Z = Z_corr * inv_sd[None, :]
        except np.linalg.LinAlgError:
            return False, -1.0, None
    B_m = Z @ S
    B_r = rad_matmul(Z, S)
    C_m = B_m @ Z.T
    absZ = np.abs(Z)
    C_r = SAFETY * (rad_matmul(B_m, Z.T) + B_r @ absZ.T) + ETA_UF
    diag_lo = np.diag(C_m) - np.diag(C_r)
    off_abs = np.abs(C_m) + C_r
    np.fill_diagonal(off_abs, 0.0)
    row_off_hi = SAFETY * np.sum(off_abs, axis=1)
    g_lo = diag_lo - row_off_hi - (8.0 * U_EPS) * (np.abs(diag_lo) + row_off_hi) - ETA_UF
    if not np.all(np.isfinite(g_lo)):
        raise ArithmeticError("Nonfinite positive-definiteness enclosure")
    lam_min = float(np.min(g_lo))
    return (lam_min > 0.0), lam_min, Z


def certify_spectral_norm_bound(M):
    """
    Rigorous upper bound sigma_hi >= ||M||_2 via Gershgorin SPD cert on sigma^2 I - M M^T > 0.
    """
    d = M.shape[0]
    MMT = M @ M.T
    MMT_sym = 0.5 * (MMT + MMT.T)
    err_mat = SAFETY * (rad_matmul(M, M.T) + np.abs(MMT - MMT_sym)) + ETA_UF
    rho_mmt = float(SAFETY * np.max(np.sum(err_mat, axis=1)))
    ev = np.linalg.eigvalsh(MMT_sym)
    lam_est = max(0.0, float(ev[-1]))
    margin = max(1e-4 * max(lam_est, 1.0), 10.0 * rho_mmt, 1e-12)
    max_diag_abs = float(np.max(np.abs(np.diag(MMT_sym))))
    for mult in (1.0, 4.0, 20.0, 100.0):
        sig_sq = lam_est + mult * margin
        sub_err = SAFETY * 8.0 * U_EPS * (sig_sq + max_diag_abs + rho_mmt) + ETA_UF
        S_mat = -MMT_sym.copy()
        idx = np.arange(d)
        S_mat[idx, idx] = sig_sq - MMT_sym[idx, idx] - rho_mmt - sub_err
        ok, _, _ = certify_spd_gershgorin(S_mat)
        if ok:
            return SAFETY * math.sqrt(sig_sq)
    return frob_hi(M)


def iv_to_mid_rad(iv_val):
    """Convert mpmath.iv.mpf to rigorous float64 (mid, rad) enclosing [iv_val.a, iv_val.b]."""
    mid = float(iv_val.mid)
    a_f = float(iv_val.a)
    b_f = float(iv_val.b)
    rad = max(abs(b_f - mid), abs(mid - a_f)) * SAFETY
    rad += 4.0 * U_EPS * max(abs(mid), abs(a_f), abs(b_f)) + ETA_UF
    return mid, rad


def build_exact_drift_interval_mps(int_cores, shifts, p_lam, q_lam, ks):
    """
    Build the 100%-exact zero-truncation direct-sum interval MPS for:
      (L_lam(r + H))(w)   on sector S_{ks}  (k* in 1..W).
    Uses exact power-of-2 Jordan similarity S = diag(1, 2^-4, 2^-4, 2^-8) on the 4-wire MPO
    and 40-digit mpmath.iv for all rational/shifted contractions.
    """
    mp.iv.dps = 40
    Nb = len(int_cores)
    inv_scales_iv = [
        (mp.iv.mpf(1) / mp.iv.mpf(1 << sh)) if sh >= 0 else mp.iv.mpf(1 << (-sh))
        for sh in shifts
    ]
    # All integer core coefficients fit in binary64 exactly. ldexp applies the dyadic exponents.
    H_f64 = [Ci.astype(np.float64) * math.ldexp(1.0, -sh) for Ci, sh in zip(int_cores, shifts)]

    lam_iv = mp.iv.mpf(int(p_lam)) / mp.iv.mpf(int(q_lam))
    lam_m, lam_r = iv_to_mid_rad(lam_iv)

    # 1. Absorbed 4-wire MPO (Q_int - (lam + 1)*I) with exact power-of-2 Jordan similarity
    #    S = diag(1, alpha, alpha, alpha^2), alpha = 2^{-4}, undone by * 256.0 at site Nb-1!
    I2 = np.array([[1.0, 0.0], [0.0, 1.0]])
    P1 = np.array([[0.0, 0.0], [0.0, 1.0]])
    B_m = np.array([[-lam_m, lam_m], [0.0, 0.0]])
    B_r = np.array([[lam_r, lam_r], [0.0, 0.0]])
    alp = 0.0625        # 2^{-4}, exact in float64
    alp2 = 0.00390625   # 2^{-8}, exact in float64
    alp2_iv = mp.iv.mpf(1) / mp.iv.mpf(256)

    # Precompute exact 2x2 mpmath.iv blocks for W[0, :, :, 3] at i=0, interior, and i=Nb-1
    def iv_block_03(is_first, is_last):
        # D_loc = [[0, 0], [1, -1]]; B_loc = [[-lam, lam], [0, 0]]; self = -(lam+1)*I2 at i=0
        z = mp.iv.mpf(0); one = mp.iv.mpf(1)
        blk = [[z, z], [one, -one]]
        if is_first:
            blk[0][0] -= lam_iv; blk[0][1] += lam_iv
            blk[0][0] -= (lam_iv + one); blk[1][1] -= (lam_iv + one)
        if is_last:
            blk[0][0] -= lam_iv; blk[0][1] += lam_iv
        bm = np.zeros((2, 2)); br = np.zeros((2, 2))
        for r in range(2):
            for c in range(2):
                m_v, r_v = iv_to_mid_rad(alp2_iv * blk[r][c])
                bm[r, c] = m_v; br[r, c] = r_v
        return bm, br

    blk03_first = iv_block_03(True, False)
    blk03_mid = iv_block_03(False, False)
    blk03_last = iv_block_03(False, True)

    int_mpo_m = []; int_mpo_r = []
    for i in range(Nb):
        Wm = np.zeros((4, 2, 2, 4), dtype=np.float64)
        Wr = np.zeros((4, 2, 2, 4), dtype=np.float64)
        Wm[0, :, :, 0] = I2
        Wm[3, :, :, 3] = I2
        bm03, br03 = blk03_first if i == 0 else (blk03_last if i == Nb - 1 else blk03_mid)
        Wm[0, :, :, 3] = bm03; Wr[0, :, :, 3] = br03
        Wm[0, :, :, 1] = alp * P1
        Wm[1, :, :, 3] = alp * B_m; Wr[1, :, :, 3] = alp * B_r
        Wm[0, :, :, 2] = alp * B_m; Wr[0, :, :, 2] = alp * B_r
        Wm[2, :, :, 3] = alp * P1
        if i == 0:
            Wm = Wm[0:1, :, :, :]; Wr = Wr[0:1, :, :, :]
        if i == Nb - 1:
            Wm = Wm[:, :, :, 3:4] * 256.0; Wr = Wr[:, :, :, 3:4] * 256.0
        wl, _, _, wr = Wm.shape
        cl, _, cr = H_f64[i].shape
        Tm = np.einsum("aobc,dbe->adoce", Wm, H_f64[i]).reshape(wl * cl, 2, wr * cr)
        absH = np.abs(H_f64[i])
        Tr_prop = np.einsum("aobc,dbe->adoce", Wr, absH).reshape(wl * cl, 2, wr * cr)
        Tr_fl = (4.0 * U_EPS) * np.einsum("aobc,dbe->adoce", np.abs(Wm), absH).reshape(wl * cl, 2, wr * cr)
        int_mpo_m.append(Tm)
        int_mpo_r.append(SAFETY * (Tr_prop + Tr_fl) + ETA_UF)

    # 2. Birth shift: lam * H(1, w_1, ..., w_{Nb-1})
    bir_m = []; bir_r = []
    v0_int = int_cores[0][0, 1, :]
    r1 = len(v0_int); r2 = int_cores[1].shape[2]
    c0_m = np.zeros((1, 2, r2), dtype=np.float64)
    c0_r = np.zeros((1, 2, r2), dtype=np.float64)
    scale_2_iv = inv_scales_iv[0] * inv_scales_iv[1]
    for b in range(2):
        for c in range(r2):
            acc = 0
            for a in range(r1):
                acc += int(v0_int[a]) * int(int_cores[1][a, b, c])
            m_v, r_v = iv_to_mid_rad(lam_iv * mp.iv.mpf(acc) * scale_2_iv)
            c0_m[0, b, c] = m_v; c0_r[0, b, c] = r_v
    bir_m.append(c0_m); bir_r.append(c0_r)
    for j in range(2, Nb):
        bir_m.append(H_f64[j].copy()); bir_r.append(np.zeros_like(H_f64[j]))
    bir_m.append(np.ones((1, 2, 1), dtype=np.float64)); bir_r.append(np.zeros((1, 2, 1), dtype=np.float64))

    # 3. Death shift: 1 * H(w_{ks+1}, ..., w_{Nb}, 1, ..., 1)
    dth_m = []; dth_r = []
    if ks >= Nb:
        vec = [mp.iv.mpf(1)]
        for j_c, Ci in enumerate(int_cores):
            cl, _, cr = Ci.shape
            sc_j = inv_scales_iv[j_c]
            nxt = [mp.iv.mpf(0)] * cr
            for a in range(cl):
                va = vec[a]
                for c in range(cr):
                    val = int(Ci[a, 1, c])
                    if val != 0:
                        nxt[c] += va * (mp.iv.mpf(val) * sc_j)
            vec = nxt
        m_v, r_v = iv_to_mid_rad(vec[0])
        for j in range(Nb):
            if j == 0:
                dth_m.append(np.full((1, 2, 1), m_v)); dth_r.append(np.full((1, 2, 1), r_v))
            else:
                dth_m.append(np.ones((1, 2, 1))); dth_r.append(np.zeros((1, 2, 1)))
    else:
        vec = [mp.iv.mpf(1)]
        for j in range(Nb - 1, Nb - ks - 1, -1):
            Ci = int_cores[j]; cl, _, cr = Ci.shape
            sc_j = inv_scales_iv[j]
            nxt = [mp.iv.mpf(0)] * cl
            for a in range(cl):
                s = mp.iv.mpf(0)
                for c in range(cr):
                    val = int(Ci[a, 1, c])
                    if val != 0:
                        s += (mp.iv.mpf(val) * sc_j) * vec[c]
                nxt[a] = s
            vec = nxt
        idx_last = Nb - ks - 1
        Clast = int_cores[idx_last]; cl, _, cr = Clast.shape
        sc_last = inv_scales_iv[idx_last]
        last_m = np.zeros((cl, 2, 1), dtype=np.float64)
        last_r = np.zeros((cl, 2, 1), dtype=np.float64)
        for a in range(cl):
            for b in range(2):
                s = mp.iv.mpf(0)
                for c in range(cr):
                    val = int(Clast[a, b, c])
                    if val != 0:
                        s += (mp.iv.mpf(val) * sc_last) * vec[c]
                m_v, r_v = iv_to_mid_rad(s)
                last_m[a, b, 0] = m_v; last_r[a, b, 0] = r_v
        for _ in range(ks):
            dth_m.append(np.ones((1, 2, 1))); dth_r.append(np.zeros((1, 2, 1)))
        for j in range(Nb - ks - 1):
            dth_m.append(H_f64[j].copy()); dth_r.append(np.zeros_like(H_f64[j]))
        dth_m.append(last_m); dth_r.append(last_r)

    # 4. Constant term: (lam - ks) * 1
    cst_mid, cst_rad = iv_to_mid_rad(lam_iv - mp.iv.mpf(ks))
    cst_m = [np.ones((1, 2, 1), dtype=np.float64) for _ in range(Nb)]
    cst_r = [np.zeros((1, 2, 1), dtype=np.float64) for _ in range(Nb)]
    cst_m[0] *= cst_mid; cst_r[0] = np.full((1, 2, 1), cst_rad)

    # Exact direct sum of the 4 terms (pure block stacking, zero rounding!)
    terms_m = [cst_m, bir_m, dth_m, int_mpo_m]
    terms_r = [cst_r, bir_r, dth_r, int_mpo_r]
    out_m = []; out_r = []
    for i in range(Nb):
        if i == 0:
            m0 = np.hstack([tm[0][:, 0, :] for tm in terms_m])
            m1 = np.hstack([tm[0][:, 1, :] for tm in terms_m])
            r0 = np.hstack([tr[0][:, 0, :] for tr in terms_r])
            r1 = np.hstack([tr[0][:, 1, :] for tr in terms_r])
            M = np.stack([m0, m1], axis=1); R = np.stack([r0, r1], axis=1)
        elif i == Nb - 1:
            m0 = np.vstack([tm[i][:, 0, :] for tm in terms_m])
            m1 = np.vstack([tm[i][:, 1, :] for tm in terms_m])
            r0 = np.vstack([tr[i][:, 0, :] for tr in terms_r])
            r1 = np.vstack([tr[i][:, 1, :] for tr in terms_r])
            M = np.stack([m0, m1], axis=1); R = np.stack([r0, r1], axis=1)
        else:
            rl = sum(tm[i].shape[0] for tm in terms_m)
            rr = sum(tm[i].shape[2] for tm in terms_m)
            M = np.zeros((rl, 2, rr), dtype=np.float64)
            R = np.zeros((rl, 2, rr), dtype=np.float64)
            ol = or_ = 0
            for tm, tr in zip(terms_m, terms_r):
                a, _, b = tm[i].shape
                M[ol:ol+a, :, or_:or_+b] = tm[i]
                R[ol:ol+a, :, or_:or_+b] = tr[i]
                ol += a; or_ += b
        # Apply sector S_{ks} projector
        if i < ks - 1:
            M[:, 1, :] = 0.0; R[:, 1, :] = 0.0
        elif i == ks - 1:
            M[:, 0, :] = 0.0; R[:, 0, :] = 0.0
        out_m.append(M); out_r.append(R)
    return out_m, out_r


def weighted_psd_join_heuristic(A0, A1, Lam, eps_s=1e-18, eps_w=1e-10):
    """
    Untrusted heuristic: nullspace-safe minimizer of tr(Lam @ P) s.t. P >= A0, P >= A1.
    Every resulting matrix P_i is 100% rigorously certified by certify_spd_gershgorin below.
    """
    S = 0.5 * (A0 + A1); S = 0.5 * (S + S.T)
    evS, US = np.linalg.eigh(S)
    mxS = float(evS[-1]) if len(evS) else 0.0
    if mxS <= 1e-30:
        return np.zeros_like(A0)
    keep = evS > eps_s * mxS
    if not np.any(keep):
        return np.zeros_like(A0)
    Uk = US[:, keep]
    s_rt = np.sqrt(evS[keep])
    s_irt = 1.0 / s_rt
    T_inv = Uk * s_irt[None, :]
    T_fwd = Uk * s_rt[None, :]
    Del = T_inv.T @ (0.5 * (A0 - A1)) @ T_inv
    Del = 0.5 * (Del + Del.T)
    W = T_fwd.T @ Lam @ T_fwd
    W = 0.5 * (W + W.T)
    evW, UW = np.linalg.eigh(W)
    trW = max(float(np.sum(np.maximum(evW, 0.0))), 1e-30)
    evW_r = np.maximum(evW, eps_w * trW / max(1, len(evW)))
    w_rt = (UW * np.sqrt(evW_r)[None, :]) @ UW.T
    w_irt = (UW * (1.0 / np.sqrt(evW_r))[None, :]) @ UW.T
    M_t = w_rt @ Del @ w_rt
    ed, V = np.linalg.eigh(0.5 * (M_t + M_t.T))
    absM = (V * np.abs(ed)[None, :]) @ V.T
    X = w_irt @ absM @ w_irt
    P = T_fwd @ (np.eye(len(s_rt)) + 0.5 * (X + X.T)) @ T_fwd.T
    return 0.5 * (P + P.T)


def dyadic_scale(int_cores, shifts, scale):
    """Multiply the first core by an exact positive binary fraction."""
    num, den = scale.numerator, scale.denominator
    if num <= 0 or den & (den - 1):
        raise ValueError("The potential scale must be a positive dyadic fraction")
    width = den.bit_length() - 1
    largest = max(abs(int(value)) for value in int_cores[0].flat)
    if largest * num > 1 << 53 or shifts[0] + width >= 1022:
        raise ValueError("The scaled core must embed exactly in normal binary64")
    return [int_cores[0] * num, *int_cores[1:]], [shifts[0] + width, *shifts[1:]]


def exact_drift(word, cores, shifts):
    """Return the intercept and slope of the generator on one word."""
    width = len(word)
    denominator = 1 << sum(shifts)

    def right_product(vector, matrix):
        return [sum(a * b for a, b in zip(vector, column)) for column in zip(*matrix)]

    def potential_numerator(bits):
        vector = [1]
        for core, bit in zip(cores, bits):
            vector = right_product(vector, core[bit])
        return vector[0]

    prefixes = [[1]]
    for core, bit in zip(cores, word):
        prefixes.append(right_product(prefixes[-1], core[bit]))
    suffixes = [None] * width + [[1]]
    for i in reversed(range(width)):
        suffixes[i] = [sum(a * b for a, b in zip(row, suffixes[i + 1]))
                       for row in cores[i][word[i]]]

    jump = next((i for i, bit in enumerate(word, start=1) if bit), width + 1)
    original = prefixes[-1][0]
    recovered = (word[jump:] + (1,) * jump)[:width]
    intercept = -jump * denominator + potential_numerator(recovered) - original
    slope = denominator + potential_numerator((1,) + word[:-1]) - original
    padded = (1,) + word + (1,)
    for index, bit in enumerate(word):
        mid = right_product(prefixes[index], cores[index][1 - bit])
        difference = sum(a * b for a, b in zip(mid, suffixes[index + 1])) - original
        if bit:
            intercept += difference
        else:
            slope += (padded[index] + padded[index + 2]) * difference
    return Fraction(intercept, denominator), Fraction(slope, denominator)


def verify_all_states(int_cores, shifts, p_lam, q_lam, tail_exact_bits=7, max_nodes=300000):
    """
    100%-rigorous certification that (L_lam(r + H))(w) < 0 for EVERY w in {0, 1}^{W-1}.
    Returns (ok, total_nodes, worst_ub, worst_ks, stats).
    """
    t0 = time.time()
    Nb = len(int_cores); W = Nb + 1
    total_nodes = 0
    worst_ub = -1e30
    worst_ks = -1
    min_gersh_all = 1e30
    max_eps_L = 0.0
    n_spd_certs = 0
    exact_leaves = 0
    exact_cores = [core.transpose(1, 0, 2).tolist() for core in int_cores]

    for ks in range(1, W + 1):
        M_m, M_r = build_exact_drift_interval_mps(int_cores, shifts, p_lam, q_lam, ks)
        i_base = min(Nb, max(ks, Nb - tail_exact_bits))

        # 1. Exact tail suffix vectors at i_base (all <= 2^{tail_exact_bits} suffixes)
        vecs_m = np.ones((1, 1), dtype=np.float64)
        vecs_r = np.zeros((1, 1), dtype=np.float64)
        for i in range(Nb - 1, i_base - 1, -1):
            bits = (0,) if i < ks - 1 else ((1,) if i == ks - 1 else (0, 1))
            pm = []; pr = []
            for b in bits:
                B_m = M_m[i][:, b, :].T; B_r = M_r[i][:, b, :].T
                cm = vecs_m @ B_m
                cr = SAFETY * (rad_matmul(vecs_m, B_m) + vecs_r @ np.abs(B_m) + np.abs(vecs_m) @ B_r + vecs_r @ B_r) + ETA_UF
                pm.append(cm); pr.append(cr)
            vecs_m = np.vstack(pm); vecs_r = np.vstack(pr)

        # 2. Certified spectral-norm bounds ||M_m[i][b]||_2 <= sig_b and Frobenius error bounds
        Mt_m = [None] * i_base
        Mt_r = [None] * i_base
        Mt_del2 = [None] * i_base
        Mt_sig = [None] * i_base
        for i in range(i_base):
            bits = (0,) if i < ks - 1 else ((1,) if i == ks - 1 else (0, 1))
            d_l = M_m[i].shape[0]; d_r = M_m[i].shape[2]
            mm = np.zeros((d_l, 2, d_r)); mr = np.zeros((d_l, 2, d_r))
            del2 = [0.0, 0.0]; sig = [0.0, 0.0]
            for b in bits:
                C_m = M_m[i][:, b, :]; C_r = M_r[i][:, b, :]
                mm[:, b, :] = C_m; mr[:, b, :] = C_r
                del2[b] = frob_hi(C_r)
                sig[b] = certify_spectral_norm_bound(C_m)
            Mt_m[i] = mm; Mt_r[i] = mr; Mt_del2[i] = del2; Mt_sig[i] = sig

        vt_m = vecs_m; vt_r = vecs_r
        n_v = vecs_m.shape[0]
        vt_rad2 = np.array([vec2_hi(vt_r[s_idx]) for s_idx in range(n_v)], dtype=np.float64)

        # 3. Untrusted prefix covariance Lam[i] (used solely to pick tight candidate ellipsoids)
        Lam = [None] * (i_base + 1)
        Lam[0] = np.ones((1, 1), dtype=np.float64)
        for i in range(i_base):
            bits = (0,) if i < ks - 1 else ((1,) if i == ks - 1 else (0, 1))
            d_nxt = Mt_m[i].shape[2]
            Ln = np.zeros((d_nxt, d_nxt), dtype=np.float64)
            for b in bits:
                Mb = Mt_m[i][:, b, :]
                Ln += Mb.T @ Lam[i] @ Mb
            Lam[i + 1] = 0.5 * (Ln + Ln.T) / len(bits)

        # 4. Build and RIGOROUSLY CERTIFY base outer ellipsoid P_ell[i_base]
        R_bar = [None] * (i_base + 1)
        P_ell = [None] * (i_base + 1)
        P_norm2 = [None] * (i_base + 1)
        R_bar_norm2 = [None] * (i_base + 1)

        rb = np.mean(vt_m, axis=0)
        R_bar[i_base] = rb
        R_bar_norm2[i_base] = vec2_hi(rb)
        D_v = vt_m - rb[None, :]
        D_r_mat = SAFETY * (vt_r + U_EPS * (np.abs(vt_m) + np.abs(rb)[None, :])) + ETA_UF

        d_b = vt_m.shape[1]
        C_emp = (D_v.T @ D_v) / max(1, n_v)
        dg_c = np.maximum(np.diag(C_emp), 0.0)
        r_col_max = np.max(D_r_mat, axis=0)
        sd_c = np.sqrt(np.maximum(dg_c, (100.0 * r_col_max) ** 2 + 1e-30))
        inv_sd_c = 1.0 / sd_c
        D_scaled = D_v * inv_sd_c[None, :]
        C_corr = (D_scaled.T @ D_scaled) / max(1, n_v)
        ev, U_e = np.linalg.eigh(0.5 * (C_corr + C_corr.T))
        mx_ev = float(ev[-1]) if len(ev) else 0.0
        floor_ev = max(1e-10 * mx_ev, 1e-24)
        ev_r = np.maximum(ev, floor_ev)
        proj = D_scaled @ U_e
        mah = np.sum((proj * proj) / ev_r[None, :], axis=1)
        sc = max(1.0, float(np.max(mah)) * 1.005)
        P_corr = (U_e * (sc * ev_r)[None, :]) @ U_e.T
        P_b = (sd_c[:, None] * P_corr) * sd_c[None, :]
        P_b = 0.5 * (P_b + P_b.T) + np.diag(np.maximum(1e-11 * dg_c, 1e-30))

        # Step 4a: Certify P_b > 0 via Z_b P_b Z_b^T >= lam_min I AND ||Z_b D_v[s]||_2^2 / lam_min <= 1
        mx_mah = 1e30
        for _att in range(6):
            ok_spd, lam_min, Z_b = certify_spd_gershgorin(P_b)
            if not ok_spd:
                raise RuntimeError(f"Base SPD cert failed at ks={ks}")
            n_spd_certs += 1
            ZD_m = D_v @ Z_b.T
            ZD_fl = rad_matmul(D_v, Z_b.T)
            ZD_hi = np.abs(ZD_m) + SAFETY * ZD_fl + ETA_UF
            mx_mah = float(np.max(SAFETY * np.sum(ZD_hi * ZD_hi, axis=1) / lam_min))
            if mx_mah <= 1.0:
                min_gersh_all = min(min_gersh_all, lam_min)
                break
            P_b = 0.5 * (P_b + P_b.T) * (mx_mah * 1.002)
        if mx_mah > 1.0:
            raise RuntimeError(f"Base containment failed at ks={ks}: mx_mah={mx_mah}")

        # Step 4b: Absorb tail interval uncertainty D_r_mat via exact Cauchy-Schwarz + weighted AM-GM,
        # and RIGOROUSLY certify P_b_fin >= w_p * P_b + w_d * diag(d_del_max) via Gershgorin SPD!
        lam_d_base = np.maximum(np.diag(Lam[i_base]), 0.0)
        mx_lb = max(float(np.max(lam_d_base)), 1e-30)
        w_base = np.sqrt(np.maximum(lam_d_base, 1e-10 * mx_lb))
        rw_dot = D_r_mat @ w_base
        d_del_max = SAFETY * np.max((rw_dot[:, None] * D_r_mat) / w_base[None, :], axis=0) + ETA_UF
        alp_b = 1e-4
        w_pb = (1.0 + alp_b) * (1.0 + 4.0 * U_EPS)
        w_db = (1.0 + 1.0 / alp_b) * (1.0 + 4.0 * U_EPS)
        base_target = 0.5 * (w_pb * P_b + (w_pb * P_b).T) + np.diag(w_db * d_del_max)
        base_err_mat = SAFETY * 8.0 * U_EPS * (w_pb * np.abs(P_b) + np.diag(w_db * d_del_max)) + ETA_UF
        d_base_round = diag_error_bound(base_err_mat, lam_diag=lam_d_base)
        P_b_fin = base_target * (1.0 + 1e-11) + np.diag(2.0 * d_base_round + 1e-11 * np.maximum(np.diag(base_target), 1e-30) + ETA_UF)
        P_b_fin = 0.5 * (P_b_fin + P_b_fin.T)
        ok_bf = False; lmin_bf = -1.0
        for _att_bf in range(10):
            S_b_raw = 0.5 * ((P_b_fin - base_target) + (P_b_fin - base_target).T) - np.diag(d_base_round)
            d_b_sub = diag_error_bound(SAFETY * 8.0 * U_EPS * (np.abs(P_b_fin) + np.abs(base_target) + np.diag(d_base_round)) + ETA_UF, lam_diag=lam_d_base)
            S_b_test = S_b_raw - np.diag(d_b_sub)
            ok_bf, lmin_bf, _ = certify_spd_gershgorin(S_b_test)
            if ok_bf:
                break
            St_sym = 0.5 * (S_b_test + S_b_test.T)
            dg_p = np.maximum(np.diag(P_b_fin), 1e-30)
            sd_p = np.sqrt(dg_p); inv_sd_p = 1.0 / sd_p
            St_corr = (inv_sd_p[:, None] * St_sym) * inv_sd_p[None, :]
            ev_c, U_c = np.linalg.eigh(0.5 * (St_corr + St_corr.T))
            thresh = 1e-12
            bad = ev_c < thresh
            if np.any(bad):
                boost_c = np.maximum(2.0 * (thresh - ev_c[bad]), thresh)
                Ub = U_c[:, bad]
                rep_c = (Ub * boost_c[None, :]) @ Ub.T
                rep = (sd_p[:, None] * rep_c) * sd_p[None, :]
            else:
                rep = np.diag(1e-11 * dg_p)
            P_b_fin = 0.5 * (P_b_fin + P_b_fin.T) + 0.5 * (rep + rep.T)
        if not ok_bf:
            raise RuntimeError(f"Base P_b_fin SPD cert failed at ks={ks}")
        n_spd_certs += 1
        min_gersh_all = min(min_gersh_all, lmin_bf)
        P_ell[i_base] = P_b_fin
        P_norm2[i_base] = certify_spectral_norm_bound(P_b_fin)

        # 5. Backward inductive outer-ellipsoid propagation & certification from i_base - 1 down to 0
        for i in range(i_base - 1, -1, -1):
            bits = (0,) if i < ks - 1 else ((1,) if i == ks - 1 else (0, 1))
            d_i = Mt_m[i].shape[0]
            P_nxt = P_ell[i + 1]
            abs_Pnxt = np.abs(P_nxt)
            rb_nxt = R_bar[i + 1]
            abs_rb_nxt = np.abs(rb_nxt)

            v_m = {}; v_r_vec = {}
            Q_m = {}; Q_err = {}
            for b in bits:
                Mb_m = Mt_m[i][:, b, :]; Mb_r = Mt_r[i][:, b, :]
                abs_Mb = np.abs(Mb_m)
                vm = Mb_m @ rb_nxt
                vr = SAFETY * (rad_matvec(Mb_m, rb_nxt) + Mb_r @ abs_rb_nxt) + ETA_UF
                v_m[b] = vm; v_r_vec[b] = vr
                Tm = Mb_m @ P_nxt
                Tr = SAFETY * (rad_matmul(Mb_m, P_nxt) + Mb_r @ abs_Pnxt) + ETA_UF
                Qm = Tm @ Mb_m.T
                Q_sym = 0.5 * (Qm + Qm.T)
                Qr = SAFETY * (
                    rad_matmul(Tm, Mb_m.T) + Tr @ abs_Mb.T + np.abs(Tm) @ Mb_r.T + Tr @ Mb_r.T
                ) + ETA_UF
                Q_err_sym = SAFETY * (0.5 * (Qr + Qr.T) + np.abs(Qm - Q_sym)) + ETA_UF
                Q_m[b] = Q_sym; Q_err[b] = Q_err_sym

            if len(bits) == 1:
                b = bits[0]
                R_bar[i] = v_m[b].copy()
                R_bar_norm2[i] = vec2_hi(R_bar[i])
                ts = 1e-6
                w_c1 = (1.0 + 1.0 / ts) * (1.0 + 4.0 * U_EPS)
                w_q1 = (1.0 + ts) * (1.0 + 4.0 * U_EPS)
                A_hat = w_q1 * Q_m[b]
                A_hat = 0.5 * (A_hat + A_hat.T)
                err_tot = SAFETY * (
                    w_c1 * np.outer(v_r_vec[b], v_r_vec[b]) + w_q1 * Q_err[b] + 8.0 * U_EPS * np.abs(A_hat)
                ) + ETA_UF
                lam_d = np.maximum(np.diag(Lam[i]), 0.0)
                d_err = diag_error_bound(err_tot, lam_diag=lam_d)
                eta = 1e-11
                certified_1 = False
                for _att in range(14):
                    P_i = 0.5 * (A_hat + A_hat.T) * (1.0 + eta) + np.diag(2.0 * d_err + 1e-30)
                    S_raw = 0.5 * ((P_i - A_hat) + (P_i - A_hat).T) - np.diag(d_err)
                    sub_err_mat = SAFETY * 8.0 * U_EPS * (np.abs(P_i) + np.abs(A_hat) + np.diag(d_err)) + ETA_UF
                    d_sub = diag_error_bound(sub_err_mat, lam_diag=lam_d)
                    ok_spd, lmin, _ = certify_spd_gershgorin(S_raw - np.diag(d_sub))
                    if ok_spd:
                        certified_1 = True
                        n_spd_certs += 1
                        min_gersh_all = min(min_gersh_all, lmin)
                        break
                    eta *= 10.0
                if not certified_1:
                    raise RuntimeError(f"1-bit inductive SPD cert failed at ks={ks}, i={i}")
                P_ell[i] = P_i
                P_norm2[i] = certify_spectral_norm_bound(P_i)
            else:
                rb = 0.5 * (v_m[0] + v_m[1])
                R_bar[i] = rb
                R_bar_norm2[i] = vec2_hi(rb)
                A_hats = {}; err_mats = {}
                Li = Lam[i]
                for b in (0, 1):
                    cb_m = v_m[b] - rb
                    cb_r = SAFETY * (v_r_vec[b] + U_EPS * (np.abs(v_m[b]) + np.abs(rb))) + ETA_UF
                    cLc = max(0.0, float(cb_m @ Li @ cb_m))
                    tLQ = max(0.0, float(np.sum(Li * Q_m[b])))
                    if cLc < 1e-30:
                        t_b = 1e6
                    elif tLQ < 1e-30:
                        t_b = 1e-6
                    else:
                        t_b = float(np.clip(math.sqrt(tLQ / cLc), 1e-4, 1e4))
                    w_c = (1.0 + t_b) * (1.0 + 4.0 * U_EPS)
                    w_q = (1.0 + 1.0 / t_b) * (1.0 + 4.0 * U_EPS)
                    cc_mat = np.outer(cb_m, cb_m)
                    abs_cb = np.abs(cb_m)
                    cc_err = SAFETY * (
                        np.outer(abs_cb, cb_r) + np.outer(cb_r, abs_cb) + np.outer(cb_r, cb_r) + 4.0 * U_EPS * np.abs(cc_mat)
                    ) + ETA_UF
                    Ah = w_c * cc_mat + w_q * Q_m[b]
                    Ah = 0.5 * (Ah + Ah.T)
                    em = SAFETY * (
                        w_c * cc_err + w_q * Q_err[b] + 8.0 * U_EPS * (w_c * np.abs(cc_mat) + w_q * np.abs(Q_m[b]))
                    ) + ETA_UF
                    A_hats[b] = Ah; err_mats[b] = em

                P_raw = weighted_psd_join_heuristic(A_hats[0], A_hats[1], Li)
                lam_d = np.maximum(np.diag(Li), 0.0)
                diag_ref = np.maximum(np.diag(P_raw), 1e-30)
                d_err_0 = diag_error_bound(err_mats[0], lam_diag=lam_d)
                d_err_1 = diag_error_bound(err_mats[1], lam_diag=lam_d)
                d_err_max = np.maximum(d_err_0, d_err_1)
                d_errs = {0: d_err_0, 1: d_err_1}

                eta = 1e-13
                certified_both = False
                P_i = 0.5 * (P_raw + P_raw.T) * (1.0 + eta) + np.diag(2.0 * d_err_max + eta * diag_ref + 1e-30)
                for _attempt in range(10):
                    ok_all = True; lmin_pair = 1e30
                    repair = np.zeros_like(P_i)
                    for b in (0, 1):
                        S_raw = 0.5 * ((P_i - A_hats[b]) + (P_i - A_hats[b]).T) - np.diag(d_errs[b])
                        sub_err_mat = SAFETY * 8.0 * U_EPS * (np.abs(P_i) + np.abs(A_hats[b]) + np.diag(d_errs[b])) + ETA_UF
                        d_sub = diag_error_bound(sub_err_mat, lam_diag=lam_d)
                        S_test = S_raw - np.diag(d_sub)
                        ok_b, lmin_b, _ = certify_spd_gershgorin(S_test)
                        if not ok_b:
                            ok_all = False
                            St_sym = 0.5 * (S_test + S_test.T)
                            dg_p = np.maximum(np.diag(P_i), 1e-30)
                            sd_p = np.sqrt(dg_p); inv_sd_p = 1.0 / sd_p
                            St_corr = (inv_sd_p[:, None] * St_sym) * inv_sd_p[None, :]
                            ev_c, U_c = np.linalg.eigh(0.5 * (St_corr + St_corr.T))
                            thresh = 1e-12
                            bad = ev_c < thresh
                            if np.any(bad):
                                boost_c = np.maximum(2.0 * (thresh - ev_c[bad]), thresh)
                                Ub = U_c[:, bad]
                                rep_c = (Ub * boost_c[None, :]) @ Ub.T
                                repair += (sd_p[:, None] * rep_c) * sd_p[None, :]
                            else:
                                repair += np.diag(1e-11 * dg_p)
                        else:
                            lmin_pair = min(lmin_pair, lmin_b)
                    if ok_all:
                        certified_both = True
                        n_spd_certs += 2
                        min_gersh_all = min(min_gersh_all, lmin_pair)
                        break
                    P_i = 0.5 * (P_i + P_i.T) + 0.5 * (repair + repair.T)
                if not certified_both:
                    raise RuntimeError(f"2-bit inductive SPD cert failed at ks={ks}, i={i}")
                P_ell[i] = P_i
                P_norm2[i] = certify_spectral_norm_bound(P_i)

        # 6. Outward-rounded Euclidean-ball branch-and-bound across sector S_{ks}
        stack = [(0, np.array([1.0]), 0.0, ())]
        while stack:
            i, Lm, eps_L, prefix = stack.pop()
            total_nodes += 1
            if eps_L > max_eps_L:
                max_eps_L = eps_L

            rb = R_bar[i]
            mean_m = float(Lm @ rb)
            mean_err = rad_dot(Lm, rb) + SAFETY * eps_L * R_bar_norm2[i] + ETA_UF
            mean_hi = mean_m + mean_err + 4.0 * U_EPS * (abs(mean_m) + mean_err)

            Pi = P_ell[i]
            PL = Pi @ Lm
            PL_r = rad_matvec(Pi, Lm)
            quad_m = float(Lm @ PL)
            quad_err = rad_dot(Lm, PL) + float(SAFETY * (np.abs(Lm) @ PL_r))
            if not all(map(math.isfinite, (mean_hi, quad_m, quad_err))):
                raise ArithmeticError("Nonfinite branch enclosure")
            quad_hi = max(0.0, quad_m + SAFETY * quad_err + 4.0 * U_EPS * (abs(quad_m) + quad_err) + ETA_UF)
            rad_hi = SAFETY * (math.sqrt(quad_hi) + eps_L * math.sqrt(P_norm2[i])) + ETA_UF
            ub = mean_hi + rad_hi + 4.0 * U_EPS * (abs(mean_hi) + abs(rad_hi)) + ETA_UF

            if ub < 0.0:
                if ub > worst_ub:
                    worst_ub = ub; worst_ks = ks
                continue

            if i == i_base:
                Lm_n2 = vec2_hi(Lm)
                vals_m = vt_m @ Lm
                vals_fl = rad_matvec(vt_m, Lm)
                leaf_ub = -1e30
                for s_idx in range(n_v):
                    vt_n2 = vec2_hi(vt_m[s_idx])
                    err_s = SAFETY * (vals_fl[s_idx] + eps_L * vt_n2 + Lm_n2 * vt_rad2[s_idx] + eps_L * vt_rad2[s_idx]) + ETA_UF
                    vm_s = float(vals_m[s_idx])
                    v_hi = vm_s + err_s + 4.0 * U_EPS * (abs(vm_s) + err_s) + ETA_UF
                    if not math.isfinite(v_hi) or v_hi >= 0.0:
                        tail = tuple((s_idx >> j) & 1 for j in reversed(range(Nb - i)))
                        word = prefix + tail
                        intercept, slope = exact_drift(word, exact_cores, shifts)
                        exact = intercept + Fraction(p_lam, q_lam) * slope
                        exact_leaves += 1
                        if exact >= 0:
                            return False, total_nodes, float(exact), ks, {
                                'time_s': time.time() - t0, 'word': word,
                                'exact_leaves': exact_leaves,
                            }
                        v_hi = math.nextafter(float(exact), math.inf)
                    if v_hi > leaf_ub:
                        leaf_ub = v_hi
                if leaf_ub < 0.0:
                    if leaf_ub > worst_ub:
                        worst_ub = leaf_ub; worst_ks = ks
                    continue
                return False, total_nodes, leaf_ub, ks, {
                    "time_s": time.time() - t0, "min_gersh": min_gersh_all,
                    "max_eps_L": max_eps_L, "n_spd_certs": n_spd_certs,
                }

            if total_nodes > max_nodes:
                return False, total_nodes, max(worst_ub, ub), ks, {
                    "time_s": time.time() - t0, "min_gersh": min_gersh_all,
                    "max_eps_L": max_eps_L, "n_spd_certs": n_spd_certs,
                }

            bits = (0,) if i < ks - 1 else ((1,) if i == ks - 1 else (0, 1))
            Lm_n2 = vec2_hi(Lm)
            for b in bits:
                Mb_m = Mt_m[i][:, b, :]
                nm = Lm @ Mb_m
                fl_n2 = vec2_hi(rad_vecmat(Lm, Mb_m))
                n_eps = SAFETY * (
                    (Mt_sig[i][b] + Mt_del2[i][b]) * eps_L + Lm_n2 * Mt_del2[i][b] + fl_n2
                ) + ETA_UF
                stack.append((i + 1, nm, n_eps, prefix + (b,)))

    return True, total_nodes, worst_ub, worst_ks, {
        'exact_leaves': exact_leaves,
        "time_s": time.time() - t0, "min_gersh": min_gersh_all,
        "max_eps_L": max_eps_L, "n_spd_certs": n_spd_certs,
    }


def main():
    int_cores, shifts = dyadic_scale(*load_exact_int_cores(), SCALE)
    lam_frac = Fraction(LAM_NUM, LAM_DEN)
    Nb = len(int_cores)
    if Nb + 1 != W_WIDTH:
        raise ValueError("Width mismatch.")
    print(
        f"[contact-1d] Verifying width W={W_WIDTH} (2^{Nb} = {1 << Nb:,} states) "
        f"at exact rational lambda = {lam_frac}, potential scale = {SCALE}...",
        file=sys.stderr, flush=True,
    )
    ok, nodes, worst_ub, worst_ks, st = verify_all_states(
        int_cores, shifts, lam_frac.numerator, lam_frac.denominator, tail_exact_bits=TAIL_EXACT_BITS
    )
    print(
        f"[contact-1d] ok={ok}, nodes={nodes:,}, worst_ub={worst_ub:+.6e} (sector k*={worst_ks}), "
        f"spd_certs={st['n_spd_certs']}, min_gersh={st['min_gersh']:.6f}, "
        f"max_eps_L={st['max_eps_L']:.2e}, exact_leaves={st['exact_leaves']}, elapsed={st['time_s']:.2f}s",
        file=sys.stderr, flush=True,
    )
    if not (ok and worst_ub < 0.0):
        raise RuntimeError(f"Certification FAILED: ok={ok}, worst_ub={worst_ub}")
    lo_str = f"{lam_frac.numerator}/{lam_frac.denominator}"
    print(json.dumps({"interval": [lo_str, UPPER_STR]}))


if __name__ == "__main__":
    main()
