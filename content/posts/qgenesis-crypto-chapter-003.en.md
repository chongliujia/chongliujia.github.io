+++
title = 'QGenesis Crypto | Building Post-Quantum Cryptography from Scratch | Chapter 003 | Cryptographic Hashing and the Sponge Construction'
date = 2026-12-22
draft = false
math = true
categories = ['Cryptography']
summary = 'Start with the avalanche effect in SHA3-256, then see how a sponge absorbs and squeezes data and how padding distinguishes SHA3-256 from SHAKE256.'
+++

*QGenesis Crypto · Chapter 003*

[GitHub project repository · chongliujia/qgenesis-crypto](https://github.com/chongliujia/qgenesis-crypto)

In the [previous chapter](/en/posts/qgenesis-crypto-chapter-002/), we used XOR to flip a bit. Flip the least significant bit of the last byte of `abc` and you get `abb`. The messages differ by one bit, yet their SHA3-256 digests differ in **135 bits**. How do we count them? And why does SHAKE256 give a different result for the same `abc` when we ask for just 32 bytes?

We'll reproduce the count in Rust, then put `abc` into the first sponge block to see where SHA3-256 and SHAKE256 begin to differ.

## 1. Ordinary hashes and cryptographic hashes

Suppose I put an installer and its digest on the same download page. You download the file, hash it again, and get a match. Does that establish that I published the installer?

It depends on where you got the digest you trust. Anyone who can replace both the file and the digest on the page can compute a fresh digest and pass the check. To verify a public software release, use an already trusted public key to verify the publisher's [digital signature](https://csrc.nist.gov/glossary/term/digital_signature) on the file or digest manifest. Parties that already share a secret key can authenticate messages with a [message authentication code (MAC)](https://csrc.nist.gov/glossary/term/message_authentication_code).

Hash tables need fast lookups and well-distributed outputs. A [CRC](https://csrc.nist.gov/glossary/term/cyclic_redundancy_check) is often used to detect accidental transmission errors. For a cryptographic hash $H$, we ask three additional questions. The distinction is **what you're given at the start**.

| Property | Given | What should be hard to find |
| --- | --- | --- |
| Preimage resistance | A random target digest $y$ | Any message $M$ such that $H(M)=y$ |
| Second-preimage resistance | A specified message $M$ | A different message $M' \ne M$ such that $H(M')=H(M)$ |
| Collision resistance | Neither message is specified | Any two distinct messages with the same digest |

Now suppose the original installer and its signed digest are fixed. Replacing the file while preserving the digest would require a second preimage.

### Why does a 256-bit digest have a 128-bit collision strength?

Assume the digests of $k$ distinct messages are independent, uniform $n$-bit strings. If a target is fixed, each attempt hits it with probability $2^{-n}$, so on average it takes about $2^n$ independent attempts. When any pair can match, there are $k(k-1)/2$ pairs. Start with the probability of seeing no collision. If the first $i$ digests are distinct, the next digest avoids all of them with probability $1-i/2^n$. Multiply these probabilities and approximate each factor using $1-x\approx e^{-x}$ to get the birthday approximation.

$$
P(\text{at least one matching pair})\approx 1-\exp\left(-\frac{k(k-1)}{2^{n+1}}\right)
$$

When $k=2^{n/2}$ and $n$ is large, the probability is about $1-e^{-1/2}\approx39.3\%$. For a probability of 50%, $k$ is about $1.177\times 2^{n/2}$. Both values have the same order of growth.

[NIST's hash function strength table](https://csrc.nist.gov/projects/hash-functions) lists classical strengths of 256 bits for SHA3-256 preimages and second preimages and 128 bits for collisions. The estimate above uses a classical model. The Grover search discussed in [Chapter 001](/en/posts/qgenesis-crypto-chapter-001/) applies to finding a given target. Collision search is a separate problem.

## 2. An avalanche effect experiment

Under the avalanche criterion, flipping one input bit should change each output bit with probability about one half. First measure the input distance. The left side gives the message bytes in hexadecimal, and the right side shows the bits of the final byte. ASCII `c` is `0x63`, and `b` is `0x62`.

```txt
abc    61 62 63      0110 0011
abb    61 62 62      0110 0010
XOR    00 00 01      0000 0001
```

XOR marks each differing position with a 1. Count those ones with `popcount` to obtain the Hamming distance between two equal-length strings.

$$
d_H(h,h')=\operatorname{popcount}(h\oplus h')
$$

The original experiment calculated both digests with OpenSSL 3.5.9. The `printf` commands avoid appending a newline, so both inputs are exactly three bytes.

```bash
printf abc | openssl dgst -sha3-256
printf abb | openssl dgst -sha3-256
```

```txt
abc  3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532
abb  c624322cc2114148993c0da40c5f12affb8d2ecd6188a7706b47ea57fe34a6f7
```

For the first byte, $\mathtt{3a}\oplus\mathtt{c6}=\mathtt{fc}$. In binary, `1111 1100` has six ones. Across all 32 pairs of bytes, the sum is 135. **Decode every pair of hexadecimal characters as one byte** before comparing. Comparing the 64 displayed characters measures a different distance.

### Count the differing bits in Rust

```rs
fn valid_hamming_lengths(a: usize, b: usize) -> bool {
    a == b && u32::try_from(a).is_ok_and(|n| n <= u32::MAX / u8::BITS)
}

#[must_use]
pub(crate) fn hamming(a: &[u8], b: &[u8]) -> Option<u32> {
    if !valid_hamming_lengths(a.len(), b.len()) {
        return None;
    }
    Some(a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum())
}
```

Check that the inputs have equal lengths because `zip` stops at the end of the shorter slice. Without this check, `abc` and `ab` would appear to have distance zero. Each byte pair contributes up to eight, and the result is a `u32`, so the function accepts at most 536,870,911 byte pairs. Two empty inputs give `Some(0)`.

The repository uses this function in its private `bitops` module to compare non-sensitive data. Run `cargo test --frozen hamming_tests` to reproduce the distance. The test already contains both digests and calculates only the distance.

### How far is 135 from 128?

In an ideal model, each bit differs independently with probability $1/2$. The distance $D$ follows a binomial distribution.

$$
D\sim\mathrm{Binomial}(256,1/2),\qquad E[D]=128,\qquad \sigma=\sqrt{256\times\tfrac12\times\tfrac12}=8
$$

The observed count of 135 is seven above the mean, less than one standard deviation. The original experiment repeated the comparison for 24 single-bit variants of `abc`. Each row lists distances from the least significant bit to the most significant bit of the byte.

| Byte with the flipped bit | Bit 0 | Bit 1 | Bit 2 | Bit 3 | Bit 4 | Bit 5 | Bit 6 | Bit 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| First byte, `61` | 120 | 124 | 129 | 121 | 109 | 121 | 124 | 130 |
| Second byte, `62` | 127 | 132 | 121 | 124 | 127 | 132 | 130 | 132 |
| Third byte, `63` | **135** | 119 | 120 | 130 | 133 | 140 | 120 | 128 |

The total was 3,028 differing bits, or about 126.17 per trial. Bit 0 in the third row is the `abc` to `abb` example above. The sample covers only 24 variants of one input. An average close to 128 is too limited to establish that every output bit flips with probability one half or that the hash is secure.

## 3. Why is it called a sponge?

A sponge can absorb water a little at a time and release it when squeezed. The construction borrows both actions. **Messages enter through the first part of the state and output is read from that part. Every permutation acts on the full state.**

SHA3-256 and SHAKE256 both use `Keccak-f[1600]`. Think of the 1,600-bit state as 25 lanes of 64 bits each. The first 17 lanes form the rate ($r=1088$ bits), and the other eight form the capacity ($c=512$ bits). The full width is $b=r+c=1600$.

```txt
              Pᵢ (136 B)
                  │ XOR
                  ▼
         ┌────────────────┬──────────────┐
Sᵢ       │ rate     136 B │ capacity 64 B│
         └────────────────┴──────────────┘
                       │ f (1600 bit)
                       ▼
         ┌────────────────┬──────────────┐
Sᵢ₊₁     │ rate     136 B │ capacity 64 B│
         └────────────────┴──────────────┘
                  ↓
             read ≤ 136 B after last block
```

### Absorbing

Start with an all-zero state. Append the domain-separation suffix, apply padding, and split the result into $r$-bit blocks. To absorb a block $P_i$, XOR it into the rate, then apply the full permutation $f$ once.

$$
S_0=0^b,\qquad S_{i+1}=f\bigl(S_i\oplus(P_i\Vert 0^c)\bigr)
$$

The $0^c$ means that this XOR leaves the capacity untouched. The permutation then mixes the full state, including the capacity. XOR the next block into that updated state.

One call to `Keccak-f[1600]` executes **24 rounds**. The rate determines how many message bits one permutation can absorb. For a fixed state width, a larger rate leaves a smaller capacity. Standard instances fix both values.

### Squeezing

After absorbing the last block, the permutation has already run. Read the requested bytes from the rate. If the first 136 bytes are exhausted and you need more output, apply the permutation again to the full state.

| Requested output | How to read it | Additional calls to $f$ |
| --- | --- | --- |
| 32 bytes from SHA3-256 | Read the first 32 bytes and stop | 0 |
| 136 bytes from SHAKE256 | Read the whole rate and stop | 0 |
| 137 bytes from SHAKE256 | Read 136 bytes, permute, then read the first byte of the new rate | 1 |

SHAKE256 is an extendable-output function (XOF). For a given message, the 32-byte output is exactly the first 32 bytes of the 137-byte output. The requested length determines where the reader stops. The reason SHA3-256 and SHAKE256 give different 32-byte results is already present before the first XOR.

## 4. Padding and domain separation

### Append the suffix, then pad to a full block

SHA3-256 appends the two bits `01` and SHAKE256 appends the four bits `1111`. Let $N$ be the string after appending the suffix, with length $m$ **bits**. The multi-rate padding `pad10*1` then appends a 1, the minimum number of zeros, and one final 1. [FIPS 202, sections 4–6](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.202.pdf).

$$
j=(-m-2)\bmod r,\qquad P=N\Vert 1\Vert 0^j\Vert 1
$$

This makes $m+j+2$ a multiple of $r$. For SHA3-256 on `abc`, the message takes 24 bits and the suffix takes two, so $m=26$. A 1,088-bit block therefore needs $1088-26-2=1060$ zeros between the two padding bits.

### Why does the code use `0x06`?

For a byte-aligned message, the suffix starts at the next unused byte. Under the [Keccak bit-packing convention](https://keccak.team/keccak_bits_and_bytes.html), the earliest bits occupy the lowest positions. For SHA3-256, the two suffix bits and the first padding bit are 0, 1, and 1. They set bits 1 and 2, giving $2+4=6$.

| Instance | Suffix and first padding bit, in insertion order | Shown from bit 7 to bit 0 | Combined byte |
| --- | --- | --- | --- |
| SHA3-256 | `0 1 1` | `0000 0110` | `0x06` |
| SHAKE256 | `1 1 1 1 1` | `0001 1111` | `0x1f` |

The final padding bit is bit 7 of the last rate byte, represented by `0x80`. With `abc` as input, each row represents 136 bytes. The middle 131 zero bytes are identical.

```txt
           Message     Combined byte     131 zero bytes     Final byte
SHA3-256   61 62 63          06              00 … 00             80
SHAKE256   61 62 63          1f              00 … 00             80
```

**The fourth byte already differs before the first permutation.** For the same `abc` input, the 32-byte SHA3-256 result starts with `3a 98 5d a7` and the 32-byte SHAKE256 result starts with `48 33 66 60`.

### What if only one byte is left?

Use the empty message as a baseline and compare messages of 134, 135, and 136 bytes. The table shows only the bytes appended to each message, in hexadecimal. `00 × 134` means 134 zero bytes.

| Message length | Bytes appended for SHA3-256 | Bytes appended for SHAKE256 | Absorbed blocks |
| --- | --- | --- | --- |
| 0 bytes | `06  00 × 134  80` | `1f  00 × 134  80` | 1 |
| 134 bytes | `06 80` | `1f 80` | 1 |
| 135 bytes | `86` | `9f` | 1 |
| 136 bytes | `06  00 × 134  80` | `1f  00 × 134  80` | 2 |

With one byte left, both XORs apply to the same position. SHA3-256 uses `0x06 ^ 0x80 = 0x86` and SHAKE256 uses `0x1f ^ 0x80 = 0x9f`. Overwriting the byte with `0x80` would erase the bits already written. A message that fills a block needs a separate padding block. The empty and 136-byte messages have the same padding. The empty message starts from a zero state, while the 136-byte message has already absorbed a message block.

### Where does output byte 137 come from?

With a 136-byte input and 137 requested output bytes, SHAKE256 calls `Keccak-f[1600]` three times. It absorbs the message block with one call and the separate padding block with another. The rate now holds the first 136 output bytes. The third call produces a new state that supplies the remaining byte.

For `abc`, the message and padding fit in one block, so the same output length takes only two calls. OpenSSL 3.5.9 gives `cf` as the final byte in this example. Its `-xoflen` option counts bytes. FIPS 202 expresses output length $d$ in bits, so 137 bytes correspond to 1,096 bits.

```bash
printf abc | openssl dgst -shake256 -xoflen 137 -binary | tail -c 1 | od -An -tx1
```

This chapter treated $f$ as a single operation. “Chapter 004 | The 200-Byte State and 24 Rounds of Keccak-f[1600]” looks inside the permutation to see how the 25 lanes change within one round. “Chapter 005 | The Sponge Construction Shared by SHA-3 and SHAKE” reconnects it to absorbing and squeezing.
