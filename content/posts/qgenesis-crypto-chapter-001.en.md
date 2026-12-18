+++
title = 'QGenesis Crypto | Building Post-Quantum Cryptography from Scratch | Chapter 001 | Foundations of Modern Cryptography and the Threat of Quantum Computing'
date = 2026-12-18
draft = false
math = true
categories = ['Cryptography']
summary = 'Learn how hashes, signatures, and modular arithmetic work, see how Shor and Grover affect cryptography, and build a first Rust arithmetic module.'
+++

*QGenesis Crypto · Chapter 001*

[GitHub project repository · chongliujia/qgenesis-crypto](https://github.com/chongliujia/qgenesis-crypto)

> **Chapter goals.** Learn the basics of modern cryptography, distinguish hashing, symmetric encryption, digital signatures, and key encapsulation, understand modular arithmetic and the mathematical foundations of classical public-key cryptography, and see how Shor's and Grover's algorithms affect these systems.

## 1. What problems does cryptography solve?

Suppose Alice wants to send Bob a message.

```txt
Transfer 100 QGX to Bob
```

Eve can intercept, alter, forge, or replay messages on an untrusted network. Cryptographic systems typically address the following security goals.

| Security property | Also known as | Question it addresses |
| --- | --- | --- |
| Confidentiality | Secrecy | Can an unauthorized party read the message? |
| Integrity | Data integrity | Has anyone altered the data without authorization? |
| Authenticity | Source authentication | Does the message or entity come from the claimed source? |
| Non-repudiation | Evidence of authorization | Is there verifiable evidence of authorization that can support later attribution? |

Non-repudiation depends on key control, identity binding, signature policy, audit records, and legal context. A signature alone is insufficient.

In a public blockchain, transaction contents are typically visible. The main goals are transaction integrity, source authentication, and proof of authorization. The protocol determines whether transactions need confidentiality.

### 1.1 Define a threat model for a transaction

Suppose Alice and Bob are legitimate users, and Eve controls the network between them. Eve can read public transmissions, drop or modify messages, send messages of her own, and resend earlier messages. We assume Alice's private key stays secret. These assumptions about what an adversary can do define the **threat model**.

```txt
Legitimate sender Alice      Untrusted network      Legitimate recipient Bob
        Message M ───────────────→ Eve ───────────────→ Received message M'
                        Reads / modifies / forges / replays
```

Changing the amount in “Transfer 100 QGX to Bob” to 900 is an integrity violation. Claiming that Alice sent a transaction she never authorized is an authenticity and authorization violation. Executing the same legitimate transaction twice is a replay or freshness failure. All three can occur on a fully public ledger.

| Scenario | Security issue | What the system needs |
| --- | --- | --- |
| Eve reads a public transaction amount | Expected on a public ledger | Privacy controls depend on the protocol |
| Eve changes the amount | Integrity | Verification with a MAC, signature, or AEAD |
| Eve impersonates Alice | Authentication | A trustworthy binding between Alice and her public key |
| Eve replays a legitimate transaction | Freshness | Nonces, sequence numbers, or state rules |
| Eve drops all messages | Availability | Fault tolerance, retries, and resource controls |

**Availability** is also a security goal. Keeping the network usable requires measures beyond encryption.

### 1.2 From classical ciphers to post-quantum cryptography

A classical shift cipher maps letter index x to (x + k) mod 26. With just 26 shifts, an attacker can try them all or use language statistics. A modern cryptographic scheme must meet its security goals against an adversary who knows the algorithm and operates within a specified resource bound.

This is Kerckhoffs's principle. Algorithms, protocols, and implementations can be open to review while keys or secret state stay protected. Public review and sound implementation both matter.

Symmetric cryptography protects data. Public-key cryptography supports key establishment and signature verification over public channels. Formal security definitions specify an adversary's abilities and probability of success. Post-quantum cryptography pursues the same security goals using mathematical assumptions intended to withstand known quantum algorithms.

### 1.3 Correctness and security

Suppose someone proposes this encryption function.

$$
E_k(m)=m,\qquad D_k(c)=c.
$$

Decryption always gives back the original message.

$$
D_k(E_k(m))=m.
$$

The ciphertext contains the plaintext verbatim, so anyone can read it. Correctness alone provides no confidentiality.

Formally, encryption correctness requires decryption to recover the message for valid keys and inputs, subject to a strict bound if the scheme permits failure. A security definition specifies what the adversary sees, what queries they can make, what they are trying to achieve, and how likely they are to succeed.

In an indistinguishability game, the adversary chooses two equal-length messages m0 and m1. The challenger picks b ∈ {0, 1} uniformly and returns the encryption of the selected message. The adversary guesses b. Random guessing succeeds with probability 1/2. A success probability of 0.8 gives an advantage of \|0.8 − 0.5\| = 0.3 under the half-scale convention.

The full IND-CPA definition also specifies keys, queries, and resource bounds. The game illustrates how to express a security guarantee in terms of probability. See “PQC-002 | Security Definitions, Attack Games, and Reductions” for the formal treatment.

## 2. The basic primitives of modern cryptography

A **cryptographic primitive** is a building block for a secure protocol. Each primitive serves a particular purpose.

| Primitive | Common examples | Purpose |
| --- | --- | --- |
| Cryptographic hash | SHA-256, SHA3-256 | Produces fixed-length digests and supports integrity checks |
| MAC | HMAC, KMAC | Authenticates messages and verifies integrity with a shared key |
| Symmetric encryption / AEAD | AES-GCM, ChaCha20-Poly1305 | Encrypts and authenticates data with a shared key |
| Digital signature | Ed25519, ECDSA, ML-DSA | Signs with a private key and verifies with a public key |
| KEM | ML-KEM | Establishes a shared secret for key derivation and AEAD |

### 2.1 Cryptographic hash functions

A cryptographic hash function maps an arbitrary-length input to a fixed-length digest.

$$
H:\{0,1\}^{*}\rightarrow\{0,1\}^{n}
$$

SHA3-256 always produces 256 bits, or 32 bytes. Its input can be text, an image, a file, or model weights.

Cryptographic hashes have three important security properties.

- **Preimage resistance.** Given a digest h, finding a message m with H(m) = h should be difficult.
- **Second-preimage resistance.** Given a message m, finding a different message m' with H(m') = H(m) should be difficult.
- **Collision resistance.** Finding any two distinct messages m and m' with the same digest should be difficult.

An infinite input space and a finite output space guarantee that collisions exist. Collision resistance makes them computationally infeasible to find. A hash has no decryption operation or decryption key.

### 2.2 Symmetric encryption

Encryption and decryption use the same shared key.

$$
c=E_k(m),\qquad m=D_k(c)
$$

AES is a common symmetric cipher. In applications, use an AEAD construction such as AES-GCM to protect confidentiality and integrity, and follow its requirements for nonce uniqueness and other parameters.

How can two parties establish and manage this shared key securely? Public-key cryptography and KEMs help answer that question.

### 2.3 Public-key cryptography

A typical public-key system uses a pair of related keys.

- **pk**, the public key, can be shared.
- **sk**, the secret or private key, must be kept confidential.

Public-key algorithms have different roles, including encryption, digital signatures, and key encapsulation. A key pair's role depends on the algorithm.

### 2.4 Digital signatures

A digital signature provides evidence that the holder of a particular private key authorized a message. Anyone with the corresponding public key can verify it.

**Notation**

| Symbol | Name | Meaning |
| --- | --- | --- |
| $m$ | Message | The bytes to sign, such as the transaction Alice wants to authorize. |
| $pk$ | Public key | The key the verifier uses. |
| $sk$ | Private key | The key the signer keeps secret. |
| $\sigma$ | Signature | A separate byte string produced by the signing algorithm. |
| $b$ | Boolean result | The verifier returns true for valid or false for invalid. |

KeyGen generates the key pair. Sign takes a private key and a message and returns a signature. Verify takes the public key, original message, and signature and returns a Boolean. The equations show the abstract inputs and outputs. Concrete parameters, randomness, and error handling depend on the algorithm.

Let m be the UTF-8 encoding of “Transfer 100 QGX to Bob.” Alice signs m with sk to obtain σ. Bob verifies σ using the received m and a trusted copy of Alice's pk. Changing the amount should invalidate the original signature. Bob needs m separately to verify the signature, and the signing operation leaves it readable.

$$
(pk,sk)=\operatorname{KeyGen}()
$$

$$
\sigma=\operatorname{Sign}(sk,m)
$$

$$
b=\operatorname{Verify}(pk,m,\sigma)
$$

The Boolean b indicates whether verification succeeded. In practice, a system also needs a message encoding, signing context, algorithm identifiers, key-to-identity binding, and replay protection.

A blockchain transaction typically carries its contents and a signature. Nodes verify whether the corresponding private key authorized the transaction. ML-DSA, which QGenesis Crypto plans to study, is a post-quantum digital signature scheme.

### 2.5 Key encapsulation mechanisms

A key encapsulation mechanism (KEM) establishes a shared secret.

**Notation and operations**

| Symbol | Name | Meaning |
| --- | --- | --- |
| $pk$ | Encapsulation key | The public key used by the encapsulating party. FIPS 203 also calls it ek. |
| $sk$ | Decapsulation key | The private key held by the decapsulating party. FIPS 203 also calls it dk. |
| $c$ | Ciphertext | The encapsulation ciphertext returned by Encaps and sent to the decapsulating party. |
| $K_A$ | Shared secret | The value Alice obtains when encapsulating. |
| $K_B$ | Shared secret | The value Bob obtains when decapsulating. |

Encaps takes a trusted encapsulation key and typically uses fresh randomness to produce both ciphertext c and shared secret K_A. Decaps takes the private decapsulation key and the received c to compute K_B.

For ML-KEM-768, the encapsulation key is 1,184 bytes, ciphertext c is 1,088 bytes, and K_A and K_B are each 32 bytes. Other schemes and parameter sets use different sizes. [NIST FIPS 203](https://csrc.nist.gov/pubs/fips/203/final).

An application protocol uses a KDF and AEAD to protect message m. KEM operations only establish the shared secret.

$$
(pk,sk)=\operatorname{KeyGen}()
$$

$$
(c,K_A)=\operatorname{Encaps}(pk)
$$

$$
K_B=\operatorname{Decaps}(sk,c)
$$

When the operations succeed, both parties obtain the same shared secret.

$$
K_A=K_B
$$

A KDF then derives an appropriate session key for AEAD to encrypt application traffic. ML-KEM is the post-quantum KEM standard we plan to study and implement.

> **Two kinds of ciphertext**
>
> In ordinary encryption, c usually denotes an encrypted application message m. KEM ciphertext helps establish a shared secret. Distinct symbols make their roles explicit, such as $c_{\mathrm{KEM}}$ for encapsulation ciphertext and $C_{\mathrm{AEAD}}$ for application ciphertext.
>
> Bob generates his key pair. Alice obtains a trusted copy of his public key, encapsulates, and sends c. Bob decapsulates, and both sides obtain the shared secret. A standard protocol then derives session keys and protects messages. Shared secrets and private keys stay off the wire. A KEM requires a separate, trustworthy binding between the public key and the peer's identity.

### 2.6 Mathematical notation and units

The formulas in this chapter require only basic mathematics. Start with the symbols below. Chapter 002 covers binary and hexadecimal arithmetic.

| Symbol | Meaning | Example |
| --- | --- | --- |
| m, M | Message or plaintext | UTF-8 byte string |
| c, C | Encryption or encapsulation ciphertext | The interface determines the role |
| k, K | Symmetric key or shared secret | A 32-byte string |
| pk, sk | Public and private keys | Verification and signing inputs, respectively |
| H(m) | Hash of m | SHA3-256(m) |
| σ | Signature | Input to Verify |
| a mod q | Canonical remainder of a modulo positive integer q | 17 mod 5 = 2 |
| ⊕ | Bitwise exclusive OR (XOR) | 1 ⊕ 1 = 0 |
| ∥ | Byte-string concatenation | ab ∥ cd = abcd |
| ⊥ | Failure or rejection with no normal return value | AEAD authentication failure |

A bit has two possible values, 0 and 1. A byte contains eight bits, and a hexadecimal digit represents four bits. Thus 32 bytes are 256 bits or 64 hexadecimal digits. Hexadecimal is a representation of bytes. For example, the UTF-8 bytes of “abc” are 61 62 63 in hexadecimal. Cryptographic functions process exact sequences of bits or bytes, so encoding, spaces, line breaks, and field order can affect their results.

$$
|\{0,1\}^n|=2^n.
$$

Each of n bits has two possible values, giving $2^n$ strings. In $\{0,1\}^*$, the star permits any finite length, including the empty string.

### 2.7 SHA3-256 inputs and outputs

Compute the digests of two messages using the public SHA3-256 standard.

```txt
Input abc (3 bytes):
3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532

Input abd (3 bytes):
f5f119fa0e57ad6839cdcd08902827a07120b6cf490e34af8f12144dc0dcec45
```

Each digest is 32 bytes. Changing one character changed 149 bits in the Python experiment. The last ASCII byte changes by three bits, so this example illustrates a small input change. The **avalanche effect** describes how a small change can alter many output bits. A single observation does not establish the security of a hash function. PQC-026 covers statistical models and further experiments.

The three hash problems differ in what the adversary is given.

- **Preimage.** Given h, find any message m with H(m) = h.
- **Second preimage.** Given a specific m, find a different message with the same digest.
- **Collision.** Find any two distinct messages m1 and m2 with the same digest.

Why are collisions easier to find? For an n-bit digest, the output space has size $N = 2^n$. Choosing k different messages gives k(k − 1)/2 pairs. When k is on the order of √N, the number of pairs is already on the order of N.

For an ideal random hash, the probability of no collision is

$$
P_{\rm no}=\prod_{j=0}^{k-1}(1-j/N).
$$

When k is small relative to N, the collision probability is approximately

$$
P_{\rm collision}\approx1-e^{-k(k-1)/(2N)}.
$$

This gives the **birthday bound**. Among 23 people with independent birthdays uniformly distributed over 365 days, the chance of a shared birthday is about 50.73%. For 20 queries to an ideal 8-bit hash, the exact collision probability is about 53.32%. Both values were checked in Python. In the ideal classical model, generic collision search for SHA3-256 takes on the order of $2^{128}$ operations, and fixed-target preimage search takes on the order of $2^{256}$. These are model-based estimates. Real inputs and hardware may have additional constraints.

### 2.8 Why a message plus a hash provides no authentication

Suppose Alice sends (m, H(m)). Eve can replace m with m', compute H(m'), and send (m', H(m')). The recipient will still see a matching digest after recomputing it. Anyone can run the public hash algorithm.

If the recipient already has the correct digest through a trusted channel, such as an authenticated release manifest, hashing can verify that the data matches the committed value.

A **message authentication code** (MAC) adds a shared secret.

$$
t=\operatorname{Tag}(k,m),\qquad b=\operatorname{Verify}(k,m,t).
$$

The legitimate recipient also holds k and checks whether the tag matches the message. A MAC uses a secret key. HMAC-SHA256 is a standard keyed construction with a specific internal structure beyond concatenating a key with a message and hashing it.

```txt
Public hashing:         message → SHA3-256 → digest
Shared-key authentication: key + message → HMAC → tag
MAC verification:       key + received_message + tag → accept / reject
```

A MAC leaves the message readable. Either holder of the key can generate a tag, so the tag generally cannot establish which party authorized a message to a third party. A digital signature can be verified with a public key.

### 2.9 Symmetric encryption, from XOR to AEAD

A four-bit example shows how the same secret can encrypt and decrypt.

```txt
m = 1010
k = 1100
c = 0110   （m XOR k）
m = 1010   （c XOR k）
```

The algebra gives (m ⊕ k) ⊕ k = m because k ⊕ k = 0. If k is as long as the message, uniformly random, independent, secret, and used once, this is the basis of a one-time pad (OTP). Reusing the key gives

$$
c_1\oplus c_2=m_1\oplus m_2.
$$

XOR is a reversible operation. A secure construction must also satisfy conditions such as the key requirements above.

Modern symmetric cryptography often uses **authenticated encryption with associated data** (AEAD).

$$
(C,T)=\operatorname{Seal}(K,N,A,M).
$$

$$
\operatorname{Open}(K,N,A,C,T)=M\text{ or }\bot.
$$

K is the key, N is the nonce, A is the associated data (AAD), and T is the authentication tag. Nonce requirements depend on the algorithm. AAD is authenticated and usually stays in the clear. For example, when encrypting model weights, the file version can be public AAD and the weights can be the plaintext. A change to the ciphertext or AAD should cause verification to fail. On failure, the implementation must withhold unauthenticated plaintext from upper layers.

AES is a 128-bit block cipher supporting 128-, 192-, and 256-bit keys. AES-GCM provides authenticated encryption using AES. Follow the specification to avoid reusing a nonce under the same GCM key. Use established AEAD constructions and analyzed protocols. “PQC-003 | Symmetric Encryption, One-Time Pads, and AEAD” covers the mathematics and Rust experiments in more detail.

### 2.10 Public-key encryption, digital signatures, and KEM workflows

For public-key encryption, anyone with Bob's public key can encrypt. Decryption requires the corresponding private key. Encryption alone may leave the sender unauthenticated. For signatures, Alice signs with her private key and others verify with her trusted public key. Signatures leave the message visible and have their own construction and security definition.

```txt
Public-key encryption: Bob's pk + message → ciphertext
                       Bob's sk + ciphertext → message

Digital signatures:    Alice's sk + message → signature
                       Alice's pk + message + signature → valid / invalid
```

A KEM establishes a shared secret. In this example, Alice already has a trusted copy of Bob's encapsulation key.

```txt
Bob：KeyGen → (pk, sk)
Bob's pk ───────────→ Alice
Alice：Encaps(pk) → (c, KA)
             c ─────→ Bob
Bob：Decaps(sk, c) → KB

Correct execution gives KA = KB under the algorithm's correctness condition.
Shared secret → standard KDF → session key → AEAD → application data
```

A **key derivation function** (KDF) takes input keying material and protocol context and derives keys of the appropriate lengths for their intended uses. Standard protocols define key schedules for sending directions and uses. Reuse across primitives requires separate analysis.

A separate mechanism must bind the KEM public key to Bob. If Eve can replace it, Alice may establish a secret with the wrong party. Certificates, authenticated key directories, and standard authenticated handshakes can provide the binding. The interaction among signatures, the KEM, KDF, and AEAD also needs analysis at the protocol level.

### 2.11 Choosing a primitive

| Goal | Consider first | Insufficient on its own |
| --- | --- | --- |
| Verify a model file against a trusted manifest | Cryptographic hash | A digest supplied by the same untrusted source |
| Authenticate a request between parties with a shared key | Standard MAC | A public hash |
| Protect and authenticate network records | Standard AEAD | Unauthenticated encryption or XOR |
| Let a third party verify a model publisher or transaction authorization | Digital signature with a trusted public key | A MAC or KEM |
| Establish a shared session secret | KEM or authenticated key-establishment protocol | SHAKE alone or a fixed password |
| Prevent double spending | A signature covering the nonce and network, plus a ledger state check | A signature or hash alone |

> When developing QGenesis Crypto, implement and verify the primitives before designing protocols. Model signatures, secure agent communication, and wallet transactions have distinct security requirements that call for distinct interfaces.

### 2.12 Python experiment A. SHA3-256 and HMAC

The Python standard library is enough to observe both primitives. Chapters 003–005 implement the core hashes in Rust. The fixed key here is a public test fixture for demonstration only.

```py
import hashlib
import hmac

m = b"Transfer 100 QGX to Bob"
changed = b"Transfer 900 QGX to Bob"
key = bytes(range(32))

digest = hashlib.sha3_256(m).digest()
changed_digest = hashlib.sha3_256(changed).digest()
tag = hmac.new(key, m, "sha256").digest()
print(digest.hex())
print(changed_digest.hex())

# Changing the message makes it fail the check against the original digest.
assert digest != changed_digest
# An attacker can recompute a public digest for the modified message.
assert hashlib.sha3_256(changed).digest() == changed_digest
# With the shared key, the recipient rejects the old tag for the modified message.
assert hmac.compare_digest(hmac.new(key, m, "sha256").digest(), tag)
assert not hmac.compare_digest(
    hmac.new(key, changed, "sha256").digest(), tag
)
```

The original message has SHA3-256 digest 1751a826066703de7c41cb2298569d45620e6d28fd94f7027d4eb796ecd98815. The modified message has digest 4d12f2f2f5157f84757fa3bbffe9976e5b65f8acdcf86e4c2a1da6f69420f6d5. The MAC test accepted the original message and rejected the modified one. This illustrates the different roles of a hash and a MAC.

## 3. Modular arithmetic

Modular arithmetic is fundamental to public-key cryptography, finite fields, and lattice-based cryptography.

```txt
17 mod 5 = 2
```

In general, if

$$
a=kq+r,\qquad 0\le r<q
$$

then

$$
a\bmod q=r
$$

Here q is the modulus and r is the remainder. Think of the integers wrapping around after q steps.

Two useful modular arithmetic identities follow.

$$
(a+b)\bmod q=((a\bmod q)+(b\bmod q))\bmod q
$$

$$
(ab)\bmod q=((a\bmod q)(b\bmod q))\bmod q
$$

These identities let us reduce intermediate values as we compute. We will use them for finite fields, polynomial arithmetic, and the number-theoretic transform (NTT).

### 3.1 Clock arithmetic, canonical remainders, and congruence

Think of a 12-hour clock as the integers modulo 12. Five hours after 10 o'clock is 3 o'clock because (10 + 5) mod 12 = 3. Modular reduction gives the position that remains after whole cycles.

| Integer a | Modulus q | Division with remainder | Canonical remainder |
| --- | --- | --- | --- |
| 17 | 5 | 17=3×5+2 | 2 |
| 20 | 17 | 20=1×17+3 | 3 |
| −3 | 17 | −3=(−1)×17+14 | 14 |
| −18 | 17 | −18=(−2)×17+16 | 16 |

For positive q, the canonical remainder lies between 0 and q − 1. Rust's signed remainder operator truncates toward zero, so `-3 % 17` gives −3. Use `(-3i64).rem_euclid(17)` to get the canonical remainder 14. Python's `%` already gives a nonnegative remainder for a positive modulus. Account for this difference when comparing implementations.

Congruence is defined by

$$
a\equiv b\pmod q\iff q\mid(a-b).
$$

The notation q ∣ (a − b) means that q divides a − b. The numbers −3, 14, and 31 belong to the same congruence class modulo 17 because their differences are multiples of 17. The same relation connects small negative coefficients to nonnegative encodings in lattice cryptography. For example, ML-KEM uses −1 ≡ 3328 mod 3329.

### 3.2 Why can we reduce before an operation?

Write a = a0 + kq and b = b0 + lq, with a0 = a mod q and b0 = b mod q.

Expanding the sum gives

$$
a+b=a_0+b_0+(k+l)q.
$$

The last term is a multiple of q and disappears when reduced modulo q. Only a0 + b0 matters.

Expanding the product gives

$$
ab=(a_0+kq)(b_0+lq)
=a_0b_0+q(a_0l+b_0k+klq).
$$

Every term with a factor q disappears as well. This identity lets us reduce after each addition or multiplication, regardless of programming language.

Take q = 17, a = 20, and b = −3.

$$
a+b=17\equiv0,\quad
a-b=23\equiv6,\quad
ab=-60\equiv8\pmod{17}.
$$

Reducing first gives the same results: 3 + 14 ≡ 0, 3 − 14 ≡ 6, and 3 × 14 ≡ 8 modulo 17.

### 3.3 Modular inverses and division

Over the real numbers, dividing by 3 is equivalent to multiplying by 1/3. For integers modulo 17, we instead look for an integer x satisfying 3x ≡ 1 mod 17. Since 3 × 6 = 18 ≡ 1, the multiplicative inverse of 3 modulo 17 is 6.

$$
3^{-1}\equiv6\pmod{17}.
$$

Thus modular division 8/3 modulo 17 gives 8 × 6 mod 17 = 14. Truncating integer division gives 2.

The inverse of a modulo q exists exactly when gcd(a, q) = 1, where gcd denotes the greatest common divisor. For example, 5 has no inverse modulo 15 because gcd(5, 15) = 5. The value of 5x modulo 15 can only be 0, 5, or 10. PQC-009 covers the proof and algorithm.

Cancellation requires an invertible factor. For example, 2 × 1 ≡ 2 × 4 mod 6 even though 1 and 4 are in different congruence classes. The factor 2 has no inverse modulo 6.

### 3.4 Computing modular powers in steps

Cryptographic algorithms frequently compute $a^e\bmod q$. The integer $a^e$ can be enormous. Square-and-multiply expands the exponent in binary and reduces after each square or multiplication.

To compute $3^{13}\bmod 17$, use 13 = 8 + 4 + 1.

| Power | Remainder modulo 17 |
| --- | --- |
| 3\^1 | 3 |
| 3\^2 | 9 |
| 3\^4 | 13 |
| 3\^8 | 16 |

This gives

$$
3^{13}\equiv16\cdot13\cdot3
=624\equiv12\pmod{17}.
$$

Repeated multiplication takes a number of steps proportional to the value of the exponent. Square-and-multiply takes a number proportional to its bit length. The Rust exercise uses public teaching values. Branches and loops that depend on secret exponent bits require a different implementation for constant-time operation.

### 3.5 How modular arithmetic appears in post-quantum cryptography

ML-KEM and ML-DSA both use polynomials with 256 coefficients.

$$
a(X)=a_0+a_1X+\cdots+a_{255}X^{255}.
$$

Coefficients are computed modulo 3329 for ML-KEM and modulo 8380417 for ML-DSA. The polynomial is reduced modulo $X^{256}+1$, so $X^{256}=-1$ in the corresponding quotient ring.

Modular addition, subtraction, multiplication, canonical representatives, and inverses prepare us for finite fields, quotient rings, and number-theoretic transforms. “Volume II | Mathematical Foundations of Cryptography” and “Volume V | Lattices and Lattice-Based Cryptography” develop these topics.

## 4. Why is classical public-key cryptography hard to break?

Cryptographic security often relies on the computational difficulty of a specific mathematical problem for a given set of parameters.

### 4.1 Integer factorization and RSA

Consider this product.

$$
61\times53=3233
$$

Multiplication is easy. Given only 3233, recovering its prime factors requires factorization. RSA security is closely connected to the difficulty of factoring large integers. The full security analysis also depends on the construction and parameters.

### 4.2 Discrete logarithms in Diffie–Hellman and ECC

A simplified discrete logarithm relation is

$$
y=g^x\bmod p
$$

Given g, x, and p, computing y is straightforward. Given g, y, and p, recovering x can be extremely difficult in an appropriate group with suitable parameters. Elliptic-curve cryptography relies on the analogous problem in elliptic-curve groups.

Factoring and discrete logarithm problems underpin traditional public-key schemes such as RSA, DH, ECDSA, and Ed25519 in the classical computing model.

### 4.3 RSA by hand

This worked example uses small public textbook parameters. Raw RSA is deterministic. Real RSA encryption and signatures require standardized constructions on top of the raw operation.

**Step 1.** Choose distinct primes p = 61 and q = 53.

$$
N=pq=3233.
$$

Euler's totient counts the invertible residue classes modulo N. For the product of two distinct primes, φ(N) = (p − 1)(q − 1) = 60 × 52 = 3120.

**Step 2.** Choose public exponent e = 17, which is coprime to 3120. Find private exponent d such that

$$
ed\equiv1\pmod{3120}.
$$

We obtain d = 2753 because 17 × 2753 = 46801 = 15 × 3120 + 1. The example public key is (N, e) = (3233, 17), and the private exponent is 2753.

**Step 3.** Encrypt integer message m = 65 by computing $c=m^e\bmod N$.

| Power | Remainder modulo 3233 |
| --- | --- |
| 65\^1 | 65 |
| 65\^2 | 992 |
| 65\^4 | 1232 |
| 65\^8 | 1547 |
| 65\^16 | 789 |

Since 17 = 16 + 1, c = 789 × 65 mod 3233 = 2790.

**Step 4.** Decrypt.

$$
m'=2790^{2753}\bmod3233=65.
$$

For m coprime to N, Euler's theorem gives $m^{\varphi(N)}\equiv 1\pmod N$. Since ed = 1 + 15φ(N), we obtain $m^{ed}\equiv m\pmod N$. For m that shares a factor with N, consider the zero and nonzero cases modulo p and q, then combine them using the Chinese remainder theorem. PQC-005 and PQC-009 give the detailed proof.

Given p and q, an adversary can compute φ(N) and derive d. Real RSA uses much larger moduli and standardized encodings such as OAEP for encryption and PSS for signatures. Factoring is one route to key recovery. Establishing equivalence with other RSA security problems requires additional proof.

### 4.4 Diffie–Hellman by hand

For this finite-field DH example, set p = 23 and g = 5. Alice chooses secret a = 6, and Bob chooses secret b = 15. Both compute a public value.

$$
A=g^a\bmod p=5^6\bmod23=8,
\quad B=g^b\bmod p=5^{15}\bmod23=19.
$$

```txt
Alice                                    Bob
Secret a=6                             Secret b=15
Public A=8 ──────────────────────────→
           ←────────────────────────── Public B=19
K_A=19^6 mod23                           K_B=8^15 mod23
   =2                                       =2
```

Why do the two sides agree?

$$
B^a=(g^b)^a=g^{ab}=(g^a)^b=A^b.
$$

An adversary sees p, g, A, and B. With a suitably chosen group and parameters, recovering the secrets or the shared value should be hard. Finding a from g and $g^a$ is the discrete logarithm problem (DLP). The computational and decisional Diffie–Hellman assumptions (CDH and DDH) concern related but distinct problems.

ECC uses a corresponding structure in an elliptic-curve group, with point addition and scalar multiplication. Given the secret scalar x and the base point G, computing public point Q = xG is easy. Recovering x from G and Q is hard for appropriate parameters. ECDSA and Ed25519 rely on hardness assumptions in the relevant elliptic-curve groups.

This example illustrates the algebra using fixed values. Secure communication requires authenticated peers, a secure random source, and a key schedule in an analyzed protocol. KEMs can replace some traditional key-establishment mechanisms in post-quantum protocols.

### 4.5 Complexity and bits of security

Measure inputs by their encoded bit length. An n-bit space has $2^n$ elements. An attack that requires about $2^s$ elementary operations is said to have an approximately s-bit work factor. Specify the operations, memory, success probability, and query model when comparing estimates.

| Bits | Number of possible values |
| --- | --- |
| 8 | 256 |
| 16 | 65536 |
| 32 | 4294967296 |
| 64 | Approximately $1.84\times10^{19}$ |
| 128 | Approximately $3.40\times10^{38}$ |

Each extra bit doubles the space for uniform exhaustive search. RSA modulus length and AES key length have different security implications. Public-key problems admit specialized mathematical attacks, and hash collisions follow a birthday bound. Estimating time from bits of security requires a concrete model of the computation.

Python experiment B checks the numerical examples.

```py
from math import gcd

p, q = 61, 53
N = p*q
phi = (p-1)*(q-1)
e = 17
d = pow(e, -1, phi)
assert d == 2753
c = pow(65, e, N)
assert c == 2790
assert pow(c, d, N) == 65

p, g, a, b = 23, 5, 6, 15
A, B = pow(g, a, p), pow(g, b, p)
assert (A, B) == (8, 19)
assert pow(B, a, p) == pow(A, b, p) == 2
assert gcd(5, 15) == 5
```

The small public parameters verify the algebra. Real keys and communications require independently analyzed constructions and suitable parameters.

## 5. How quantum computing changes cryptographic security

### 5.1 Classical bits and qubits

> **Reading guide.** Allow about 60–90 minutes. Start with bits and qubits, then work through complex numbers, basis vectors, and amplitudes. Use the examples to explain how the three core formulas describe a state, its measurement probabilities, and the action of a gate. No prior quantum mechanics is required.

#### 5.1.1 What is a classical bit?

A **bit**, short for binary digit, is the basic unit of classical information. It can take the value 0 or 1. A digital circuit, for example, can use two different voltage ranges for those states.

Reading an ideal classical bit prepared as 0 gives 0. Reading one prepared as 1 gives 1. A coin toss can choose which value to prepare. Once prepared, the bit holds a single value.

An n-bit register has $2^n$ possible bit strings. For two bits, they are 00, 01, 10, and 11. A particular register state holds one of these strings.

#### 5.1.2 What is a qubit, and why does it need two numbers?

A **qubit**, short for quantum bit, is the basic unit of quantum information. It can be encoded in a physical system with two distinguishable quantum states, such as suitably controlled atomic energy levels or a superconducting circuit.

The standard basis states for a qubit are $|0\rangle$ and $|1\rangle$. The angle bracket is part of the notation for a state vector.

In **Dirac notation**, a ket $|v\rangle$ denotes a column vector. The computational basis for a single qubit is

$$
|0\rangle=\begin{bmatrix}1\\0\end{bmatrix},
\qquad |1\rangle=\begin{bmatrix}0\\1\end{bmatrix}.
$$

| Symbol | Meaning | Vector representation |
| --- | --- | --- |
| $\lvert0\rangle$ | Zero basis state | Column vector with entries [1, 0] |
| $\lvert1\rangle$ | One basis state | Column vector with entries [0, 1] |
| $\lvert\psi\rangle$ | General pure state | Column vector of two complex amplitudes |
| $\alpha$ | Amplitude of the zero basis state | Complex number |
| $\beta$ | Amplitude of the one basis state | Complex number |

The variable ψ denotes this quantum state. The variables α and β can take different complex values.

The first formula describes a single-qubit pure state.

$$
|\psi\rangle=\alpha|0\rangle+\beta|1\rangle.
$$

Substituting the basis vectors gives ordinary vector addition.

$$
|\psi\rangle=
\alpha\begin{bmatrix}1\\0\end{bmatrix}
+\beta\begin{bmatrix}0\\1\end{bmatrix}
=\begin{bmatrix}\alpha\\\beta\end{bmatrix}.
$$

This is a basis expansion of a two-dimensional complex vector. The coordinates α and β are **probability amplitudes**. If α = 1 and β = 0, the state is the zero basis state. If α = 0 and β = 1, it is the one basis state. If both are nonzero, it is a superposition relative to the computational basis.

This discussion covers single-qubit pure states. General mixed states use density matrices, which come later.

#### 5.1.3 What is a complex number?

Numbers such as 0, 1, −2, and 0.5 are real. Complex numbers also use the imaginary unit i, defined by $i^2=-1$.

$$
z=a+bi.
$$

For complex number z, a is the real part and b is the imaginary part, the real coefficient of i. Both are coordinates of z.

The complex number 3 + 4i corresponds to the point (3, 4). The horizontal axis is real and the vertical axis is imaginary.

The **complex conjugate**, written $\bar z$ or $z^*$, reverses the sign of the imaginary part.

$$
\bar z=a-bi.
$$

The **modulus** of a complex number is its distance from the origin in the complex plane. Integer modular reduction, discussed in section 3, computes a remainder.

$$
|z|=\sqrt{a^2+b^2}.
$$

Its squared magnitude is

$$
|z|^2=z\bar z=(a+bi)(a-bi)=a^2+b^2.
$$

For z = 3 + 4i, the magnitude is 5 and its square is 25. For z = i, both are 1. Here $i^2=-1$ while $|i|^2=1$.

Measurement probabilities use the squared magnitudes of α and β, which are nonnegative real numbers.

#### 5.1.4 Why do amplitudes satisfy a normalization condition?

A computational-basis measurement produces either 0 or 1. Their probabilities sum to 1.

The **Born rule** assigns each basis outcome a probability equal to the squared magnitude of the corresponding amplitude. It is a fundamental measurement rule of quantum theory.

Let P(0) and P(1) be the probabilities of getting 0 and 1.

$$
P(0)=|\alpha|^2,\qquad P(1)=|\beta|^2.
$$

The two outcomes are mutually exclusive and exhaustive, so

$$
|\alpha|^2+|\beta|^2=1.
$$

This is **normalization**. In linear algebra terms, the state vector has Euclidean norm 1.

**Example A. A superposition with equal probabilities.** If α = β = 1/√2, each squared magnitude is 1/2, and the probabilities sum to 1.

$$
|\psi\rangle=
\begin{bmatrix}1/\sqrt2\\1/\sqrt2\end{bmatrix},
\qquad
P(0)=P(1)=\frac12.
$$

Setting α = β = 1/2 would give a sum of 1/4 + 1/4 = 1/2. Such a vector must be normalized before it can represent a pure state.

**Example B. Unequal probabilities with a complex amplitude.**

$$
\alpha=\frac{\sqrt3}{2},\quad
\beta=\frac{i}{2},\quad
|\psi\rangle=\begin{bmatrix}\sqrt3/2\\i/2\end{bmatrix}.
$$

Compute the two probabilities.

$$
P(0)=\left|\frac{\sqrt3}{2}\right|^2=\frac34,
\qquad
P(1)=\left|\frac{i}{2}\right|^2=\frac14.
$$

The probability of 0 is 75%, and the probability of 1 is 25%. The amplitudes can be complex, while the probabilities are nonnegative real numbers.

**Example C. Normalize a vector.** The nonzero column vector v with entries (3, 4) has norm √(9 + 16) = 5. Dividing each entry by 5 gives a normalized state with entries (3/5, 4/5) and probabilities 9/25 = 36% and 16/25 = 64%. Normalization requires a nonzero vector.

#### 5.1.5 What does measurement do?

A computational-basis measurement reads the qubit using the zero and one basis states and returns one classical outcome.

In the 75%–25% example, a single ideal measurement returns either 0 or 1. Estimating the probabilities or recovering information about the state requires further measurements on newly prepared states.

In an ideal projective measurement, outcome 0 leaves the qubit in the zero basis state, up to an irrelevant global phase. Outcome 1 leaves it in the one basis state. This update is often called **collapse**. If nothing else acts on the qubit, immediately measuring again in the same basis gives the same result.

To estimate the original probabilities, repeatedly prepare the same initial state and measure separately. Across 1,000 independent preparations, the expected counts are 750 zeros and 250 ones. Actual counts will vary across samples.

```txt
Prepare the same initial quantum state before each trial
     ├─ Trial 1 → 0
     ├─ Trial 2 → 1
     ├─ Trial 3 → 0
     └─ ……
Aggregate the outcomes to estimate the original probability distribution.

Each trial starts with a newly prepared state.
```

#### 5.1.6 Quantum gates as matrix-vector products

The linear transform y = Wx appears often in AI. An ideal single-qubit gate similarly applies a 2 × 2 complex matrix to a two-dimensional complex vector.

The symbols in the equation are

| Symbol | Meaning |
| --- | --- |
| $\lvert\psi\rangle$ | State before applying the gate |
| $U$ | Unitary operator, represented here by a 2 × 2 complex matrix |
| $\lvert\psi'\rangle$ | State after applying the gate, indicated by the prime |
| $U^\dagger$ | Conjugate transpose of U |
| $I$ | Identity matrix |

The second formula gives the new state.

$$
|\psi'\rangle=U|\psi\rangle.
$$

Denote the four entries of U by u00, u01, u10, and u11. The matrix product is

$$
\begin{bmatrix}\alpha'\\\beta'\end{bmatrix}
=\begin{bmatrix}u_{00}&u_{01}\\u_{10}&u_{11}\end{bmatrix}
\begin{bmatrix}\alpha\\\beta\end{bmatrix}
=\begin{bmatrix}
u_{00}\alpha+u_{01}\beta\\
u_{10}\alpha+u_{11}\beta
\end{bmatrix}.
$$

This is standard matrix-vector multiplication over complex numbers. A quantum gate also imposes a constraint on U.

#### 5.1.7 Unitary matrices and the condition U†U = I

General matrices can change the length of a vector. For example, 2I takes a unit vector to one of length 2, giving a squared norm of 4. Such a transform cannot describe an ideal quantum gate in a closed system.

A quantum gate preserves norms and inner products and is reversible. A square matrix U is **unitary** when

$$
U^\dagger U=I.
$$

The matrix on the right is the identity.

$$
I=\begin{bmatrix}1&0\\0&1\end{bmatrix}.
$$

Multiplying it by a column vector leaves that vector unchanged. The dagger in U† denotes the conjugate transpose, which exchanges rows and columns and conjugates each entry.

Consider the phase gate S.

$$
S=\begin{bmatrix}1&0\\0&i\end{bmatrix},
\quad
S^\dagger=\begin{bmatrix}1&0\\0&-i\end{bmatrix}.
$$

Multiplying gives

$$
S^\dagger S
=\begin{bmatrix}1&0\\0&(-i)i\end{bmatrix}
=\begin{bmatrix}1&0\\0&1\end{bmatrix}=I.
$$

So S is unitary. Using the ordinary transpose would give an incorrect second diagonal entry of −1.

**Why does unitarity preserve the total probability?** The conjugate transpose of a ket is a bra, $\langle\psi|=[\bar\alpha,\bar\beta]$. The inner product $\langle u|v\rangle$ is the conjugate transpose of the first vector multiplied by the second.

Taking the inner product of a state with itself gives its squared norm.

$$
\langle\psi|\psi\rangle
=\bar\alpha\alpha+\bar\beta\beta
=|\alpha|^2+|\beta|^2=1.
$$

After applying U, the squared norm is

$$
\begin{aligned}
\|\psi'\|^2
&=(U\psi)^\dagger(U\psi)\\
&=\psi^\dagger U^\dagger U\psi\\
&=\psi^\dagger I\psi\\
&=\|\psi\|^2=1.
\end{aligned}
$$

Double bars denote the vector norm. The second step uses $(AB)^\dagger=B^\dagger A^\dagger$. The third uses unitarity. An ideal unitary gate therefore preserves normalization.

Also, $U^{-1}=U^\dagger$, so the inverse gate recovers the state. Measurement and general noise processes require models that go beyond unitary gates acting on pure states of the same dimension.

#### 5.1.8 Two basic gates, X and H

**Pauli-X, the qubit flip gate**

$$
X=\begin{bmatrix}0&1\\1&0\end{bmatrix}.
$$

X swaps the amplitudes α and β. Its action on the zero basis state is

$$
X|0\rangle=
\begin{bmatrix}0&1\\1&0\end{bmatrix}
\begin{bmatrix}1\\0\end{bmatrix}
=\begin{bmatrix}0\\1\end{bmatrix}
=|1\rangle.
$$

X behaves like the classical NOT gate on basis states. On a superposition, it swaps amplitudes according to the same linear rule.

**Hadamard gate (H)**

$$
H=\frac1{\sqrt2}
\begin{bmatrix}1&1\\1&-1\end{bmatrix}.
$$

Apply H to the zero basis state.

$$
H|0\rangle
=\frac1{\sqrt2}\begin{bmatrix}1\\1\end{bmatrix}
=\frac{|0\rangle+|1\rangle}{\sqrt2}.
$$

Apply H to the one basis state.

$$
H|1\rangle
=\frac1{\sqrt2}\begin{bmatrix}1\\-1\end{bmatrix}
=\frac{|0\rangle-|1\rangle}{\sqrt2}.
$$

The outputs are the plus and minus states, $|+\rangle$ and $|-\rangle$. Either state yields 0 or 1 with probability 50% in the computational basis. The sign of the second amplitude encodes a different relative phase.

Apply H again.

$$
H|+\rangle=|0\rangle,\qquad H|-\rangle=|1\rangle.
$$

For the plus state, the zero amplitude is (1 + 1)/2 = 1, and the one amplitude is (1 − 1)/2 = 0. For the minus state, the roles reverse. These are examples of constructive and destructive interference.

| Initial state | After one H | Probability of 0 at that point | After a second H without measurement in between |
| --- | --- | --- | --- |
| Zero basis state | Plus state | 50% | Zero basis state |
| One basis state | Minus state | 50% | One basis state |

Matrix multiplication also gives H² = I. Measuring in the computational basis between the two H gates changes the state and can prevent recovery.

> A classical random mixture with a 50% chance of 0 or 1 carries no relative phase. The plus and minus states start with the same computational-basis probabilities, yet H gives a different deterministic result for each. Interference depends on amplitudes and phases.

#### 5.1.9 Comparing quantum states and vectors in AI

| Property | Neural-network linear layer | Quantum pure state and ideal gate |
| --- | --- | --- |
| Vector entries | Typically real numbers | Complex amplitudes |
| Vector length | Usually has no fixed norm requirement | State norm is 1 |
| Matrix | Can be non-invertible or non-unitary | An ideal gate in a closed system is unitary |
| Reading results | Each stored activation is directly accessible | Measurement gives one outcome per trial |
| Nonlinearity | Can use activations such as ReLU | Ideal unitary evolution is linear. Measurement follows separate rules. |

An n-qubit pure state is generally described by $2^n$ complex amplitudes. Measuring once in the computational basis gives one n-bit string. Quantum algorithms use interference to shape the distribution of possible outcomes. A classical simulator can inspect every amplitude because it stores the full mathematical representation in memory.

Shor's algorithm uses periodic structure and phase estimation. Grover's uses phase marking and reflection to amplify a target amplitude. Sections 5.2 and 5.3 connect those operations to cryptography.

#### 5.1.10 Verify the calculations in Python

This Python 3 experiment uses the standard library and built-in complex numbers. A tuple represents a column vector, two rows represent a 2 × 2 matrix, and 1j represents i.

```py
from math import sqrt

def apply(U, v):
    # Take the dot product of each row with the input column vector.
    return tuple(sum(a*b for a, b in zip(row, v)) for row in U)

def probabilities(v):
    # The squared magnitude of a complex number is abs(z)**2.
    p = tuple(abs(x)**2 for x in v)
    assert abs(sum(p)-1.0) < 1e-12
    return p

def dagger(U):
    # Transpose the matrix and conjugate each entry.
    return tuple(tuple(U[j][i].conjugate() for j in range(2))
                 for i in range(2))

def multiply(A, B):
    return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))
                       for j in range(2)) for i in range(2))

zero = (1, 0)
one = (0, 1)
s = 1/sqrt(2)
H = ((s, s), (s, -s))
X = ((0, 1), (1, 0))
S = ((1, 0), (0, 1j))

# Check U†U = I for each of the three gates.
for U in (H, X, S):
    product = multiply(dagger(U), U)
    for i in range(2):
        for j in range(2):
            assert abs(product[i][j] - int(i == j)) < 1e-12

v = (sqrt(3)/2, 1j/2)
print("Probabilities for complex amplitudes:", probabilities(v))

for name, v in (("zero", zero), ("one", one)):
    after_h = apply(H, v)
    after_hh = apply(H, after_h)
    print(name, "after one H:", probabilities(after_h))
    print(name, "after two H gates:", probabilities(after_hh))
    assert all(abs(a-b) < 1e-12 for a, b in zip(after_hh, v))
```

The expected probabilities are (0.75, 0.25) for the complex-amplitude example. After one H, both basis states produce (0.5, 0.5). After two H gates, they return to (1, 0) and (0, 1), respectively. Floating-point output can show approximations such as 0.4999999999999999. Compare using an appropriate tolerance.

Python checks of squared magnitudes, the unitarity of H, X, and S, the X swap, interference, and measurement probabilities passed. The experiment demonstrates classical linear algebra simulation. A security proof requires separate analysis.

### 5.2 Shor's algorithm

Peter Shor's 1994 quantum algorithm can solve integer factorization and discrete logarithm problems in polynomial time in an ideal quantum computing model.

| Traditional algorithm family | Underlying mathematical problem | Effect of Shor's algorithm |
| --- | --- | --- |
| RSA | Large-integer factorization | Efficiently solvable in the quantum model |
| DH | Discrete logarithms | Efficiently solvable in the quantum model |
| ECC / ECDSA | Elliptic-curve discrete logarithms | Efficiently solvable in the quantum model |
| Ed25519 | Elliptic-curve discrete logarithms | Efficiently solvable in the quantum model |

Practical attacks require a fault-tolerant quantum computer with sufficient scale and error correction.

### 5.3 Grover's algorithm

Grover's algorithm offers a quadratic reduction in query complexity for unstructured search. Classical exhaustive search takes on the order of

$$
O(2^n)
$$

Ideal quantum search takes on the order of

$$
O(2^{n/2})
$$

Actual attacks also depend on quantum circuit costs, error correction, algorithm structure, and the security property being attacked. A longer symmetric key provides a larger margin against key search.

### 5.4 Why study post-quantum cryptography?

**Post-quantum cryptography** (PQC) develops schemes that run on classical computers and aim to withstand known classical and quantum attacks.

| Field | Examples | Role in this project |
| --- | --- | --- |
| Quantum computing | Qubits, quantum gates, Shor's and Grover's algorithms | Understand the attack model |
| Quantum cryptography | BB84 and quantum key distribution (QKD) | Further study |
| Post-quantum cryptography | ML-DSA, ML-KEM, SLH-DSA | Core research and development |

Deploying PQC requires classical hardware. Its security depends on public standards, parameter selection, correct implementation, and continued cryptanalysis.

### 5.5 A two-number view of a quantum state

For an AI engineer, a single qubit can be understood as a vector of two complex numbers. Quantum state vectors must be normalized, and gates in an ideal closed system must be unitary.

$$
|0\rangle=\begin{bmatrix}1\\0\end{bmatrix},
\quad |1\rangle=\begin{bmatrix}0\\1\end{bmatrix}.
$$

In Dirac notation, the ket is a column vector and its bra is the conjugate transpose. The state $(\alpha,\beta)^T$ has squared norm 1. Its amplitudes can be negative or complex. Its probabilities are squared magnitudes.

Consider these two states.

$$
|+\rangle=\frac{|0\rangle+|1\rangle}{\sqrt2},
\qquad |-\rangle=\frac{|0\rangle-|1\rangle}{\sqrt2}.
$$

Both give 0 or 1 with probability 1/2 in the computational basis. Their relative phases differ. Apply the Hadamard gate.

$$
H=\frac{1}{\sqrt2}\begin{bmatrix}1&1\\1&-1\end{bmatrix}.
$$

Direct calculation gives $H|+\rangle=|0\rangle$ and $H|-\rangle=|1\rangle$. Interference can produce different measurement outcomes for states with identical initial probabilities. This behavior underlies the quantum Fourier transform (QFT) and Grover's algorithm.

### 5.6 Superposition, interference, entanglement, and measurement

An n-qubit pure state generally requires $2^n$ complex amplitudes to describe. A single computational-basis measurement returns an n-bit result. Quantum algorithms use coherent operations to amplify amplitudes associated with useful outcomes or cancel amplitudes associated with unwanted ones.

Consider this Bell state.

$$
|\Phi^+\rangle=\frac{|00\rangle+|11\rangle}{\sqrt2}.
$$

It cannot be factored into independent single-qubit pure states. A measurement gives either 00 or 11, each with probability 1/2. Looking at either bit alone gives a uniform distribution. Entanglement is a property of the joint quantum state beyond classical correlation. It cannot transmit a message faster than light.

A dense classical simulator that stores 16 bytes per amplitude needs about 16 GiB to store amplitudes for 30 qubits, before accounting for containers and other overhead. This simulation cost grows exponentially with the qubit count. Volume III builds a small state-vector simulator in pure Rust.

### 5.7 Shor's algorithm. How periods help factor integers

Use the small public values N = 15 and a = 2 to examine a sequence of modular powers.

| x | 2\^x mod15 |
| --- | --- |
| 0 | 1 |
| 1 | 2 |
| 2 | 4 |
| 3 | 8 |
| 4 | 1 |
| 5 | 2 |

The smallest positive period is r = 4. If a is coprime to N and r is even, let $x=a^{r/2}\bmod N$. Then

$$
x^2\equiv1\pmod N
\quad\Longrightarrow\quad (x-1)(x+1)\equiv0\pmod N.
$$

If x is neither 1 nor −1 modulo N, GCD computations can yield nontrivial factors. In this example, x = 2² = 4, giving gcd(4 − 1, 15) = 3 and gcd(4 + 1, 15) = 5.

Finding r for a large integer is the hard part. Shor's algorithm connects period finding to quantum phase estimation and the QFT, then uses classical continued fractions and GCD calculations in post-processing. This small example demonstrates the reduction from period finding to factoring.

Shor's factoring and discrete logarithm algorithms threaten RSA and discrete-logarithm-based public-key systems, respectively. In an ideal quantum computing model, they run in time polynomial in the input bit length. Extracting real RSA or ECC keys would require quantum hardware of sufficient scale and reliability.

### 5.8 Grover's algorithm. Four-element amplitude amplification

Suppose only index 2 among 0, 1, 2, and 3 satisfies a public toy condition. All four initial amplitudes are 1/2, so the initial success probability is 1/4. A phase oracle negates the target amplitude. The diffusion step then reflects all amplitudes about the mean.

| Stage | Amplitude 0 | Amplitude 1 | Amplitude 2 | Amplitude 3 |
| --- | --- | --- | --- | --- |
| Initial state | 1/2 | 1/2 | 1/2 | 1/2 |
| After phase marking | 1/2 | 1/2 | −1/2 | 1/2 |
| After reflection about the mean of 1/4 | 0 | 0 | 1 | 0 |

The reflection $a_i'=2\overline a-a_i$ uses the mean amplitude. The final probability of the target is 1.

More generally, suppose there are M solutions among N candidates. Set θ = arcsin√(M/N). After t Grover iterations, the ideal success probability is

$$
P_t=\sin^2((2t+1)\theta).
$$

When solutions are sparse, about O(√(N/M)) queries suffice for a high success probability. With one target in an n-bit space, the ideal query count falls from order $2^n$ to order $2^{n/2}$. This applies to the unstructured search query model. Other algorithms and security properties require separate analysis.

Python experiment C simulates four real amplitudes using ordinary Python.

```py
from math import gcd

assert [pow(2, x, 15) for x in range(5)] == [1,2,4,8,1]
assert gcd(4-1,15) == 3 and gcd(4+1,15) == 5

a = [0.5]*4
prob = []
for t in range(4):
    prob.append(a[2]**2)
    a[2] = -a[2]
    mean = sum(a)/len(a)
    a = [2*mean-x for x in a]
assert prob == [0.25,1.0,0.25,0.25]
```

The experiment passes. After a second iteration, the success probability decreases, a phenomenon called **overrotation**. The classical simulation already knows the public target and illustrates the mathematics. “Volume III | Quantum Computing and Quantum Information” gives the derivation.

### 5.9 How Shor and Grover affect different primitives

| Primitive | Classical foundation or security goal | Effect in an ideal quantum attack model |
| --- | --- | --- |
| RSA | Integer factorization | Shor's algorithm threatens its traditional security foundation |
| DH / ECDH | Hard problems in finite-field or elliptic-curve groups | Shor's algorithm solves the corresponding discrete logarithm problem |
| ECDSA / Ed25519 | Elliptic-curve signature assumptions | Shor's algorithm threatens keys and authorization tied to long-lived public keys |
| AES | Symmetric encryption and generic key search | Grover's algorithm offers a quadratic query advantage over a still-large search space |
| SHA-256 / SHA3-256 | Preimage, second-preimage, and collision resistance | Preimage and collision search have distinct quantum query complexities |
| ML-KEM / ML-DSA | Module-lattice hardness assumptions | No generic efficient Shor-like solution is known. Analyze each scheme and parameter set. |
| SLH-DSA | Hash-based signature assumptions | Security depends on hash properties, parameters, and quantum security analysis |

In ideal generic key search with one target, AES-128 takes on the order of $2^{128}$ classical queries or $2^{64}$ Grover queries. For AES-256, the corresponding figures are $2^{256}$ and $2^{128}$. These estimates count queries. A quantum oracle requires reversible encryption and verification, circuit depth, error correction, and auxiliary space. Hash collision search has separate bounds.

Hardware estimates must distinguish physical qubits from logical qubits protected by error correction. They must also account for physical error rates, logical gate counts, error correction overhead, parallelism, and runtime. Assessing whether a device could mount an attack requires these details. A precise calendar year for such a device is uncertain.

### 5.10 Harvest now, decrypt later

An attacker can record encrypted traffic today and try to recover its plaintext in the future if a sufficiently strong quantum attack breaks the relevant key establishment scheme. This is known as **harvest now, decrypt later**. The risk depends on the protocol, algorithms, captured traffic, and how keys are protected.

Let X be the years data must remain secret, Y the years required to migrate, and Z an estimate of the years until a viable attack. If X + Y > Z, migration needs early planning. Use Z as a scenario variable. [NIST PQC migration guidance](https://pages.nist.gov/nccoe-migration-post-quantum-cryptography/) and [NIST introduction to PQC](https://www.nist.gov/cybersecurity-and-privacy/what-post-quantum-cryptography).

### 5.11 Three post-quantum standards for QGenesis

NIST published the following standards on August 13, 2024. They define different parameters, so security and performance comparisons need the specific parameter set.

| Standard | Algorithm | Purpose | Mathematical foundation |
| --- | --- | --- | --- |
| [FIPS 203](https://csrc.nist.gov/pubs/fips/203/final) | ML-KEM | Shared-secret encapsulation | Problems related to Module-LWE |
| [FIPS 204](https://csrc.nist.gov/pubs/fips/204/final) | ML-DSA | Public-key digital signatures | Module-lattice assumptions |
| [FIPS 205](https://csrc.nist.gov/pubs/fips/205/final) | SLH-DSA | Stateless hash-based signatures | Hash-based signature assumptions |

ML-KEM derives from Kyber, ML-DSA from Dilithium, and SLH-DSA from SPHINCS+. Use the FIPS versions for normative interfaces and encodings. The FIPS 203 and FIPS 204 publication pages also list potential errata. Review individual entries before implementing either standard.

Three applications connect these standards to AI engineering.

- **Signing model weights, data manifests, and releases.** Use trusted public keys and a well-defined manifest. Determining whether a model has a backdoor requires separate analysis.
- **Authenticated key establishment between agents or services.** Use ML-KEM as part of a standardized protocol with peer authentication, a KDF, and AEAD.
- **Post-quantum authorization for blockchain transactions.** ML-DSA and SLH-DSA are possible signature primitives. Consensus, replay protection, state, and key management have their own security requirements.

QGenesis starts with existing standards and their mathematical primitives, then develops independent reference implementations for correctness and engineering validation. Protecting real secrets or assets requires audited code.

## 6. Rust lab. A first modular arithmetic module

Initialize the project.

```bash
cargo new qgenesis-crypto --lib
cd qgenesis-crypto
```

The project starts with this structure.

```txt
qgenesis-crypto/
├── Cargo.toml
└── src/
    ├── lib.rs
    └── math.rs
```

src/`lib.rs`：

```rs
#![forbid(unsafe_code)]

pub mod math;
```

src/`math.rs`：

```rs
pub fn mod_add(a: u64, b: u64, q: u64) -> u64 {
    assert!(q > 0);
    ((a as u128 + b as u128) % q as u128) as u64
}

pub fn mod_sub(a: u64, b: u64, q: u64) -> u64 {
    assert!(q > 0);

    let a = a as u128 % q as u128;
    let b = b as u128 % q as u128;
    let q = q as u128;

    ((a + q - b) % q) as u64
}

pub fn mod_mul(a: u64, b: u64, q: u64) -> u64 {
    assert!(q > 0);
    ((a as u128 * b as u128) % q as u128) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mod_add() {
        assert_eq!(mod_add(17, 9, 5), 1);
    }

    #[test]
    fn test_mod_sub() {
        assert_eq!(mod_sub(3, 7, 5), 1);
    }

    #[test]
    fn test_mod_mul() {
        assert_eq!(mod_mul(7, 8, 5), 1);
    }
}
```

Run the tests.

```bash
cargo test
```

### Why use u128?

The product of two maximum u64 values can overflow u64, but it fits in u128.

$$
(2^{64}-1)^2<2^{128}
$$

Widen the operands to u128 before multiplying and reducing to avoid intermediate u64 overflow. Widen before addition for the same reason.

This teaching code uses an assertion for q = 0. Its remainder operations, branches, and runtime behavior have no constant-time guarantees. Reserve it for public inputs. Later chapters study Barrett and Montgomery reduction.

### 6.1 Setting up the Rust project and its files

If you need Rust, follow the installation guide, then check the toolchain in a terminal. [Official Rust installation instructions](https://www.rust-lang.org/tools/install).

```bash
rustc --version
cargo --version
```

rustc is the compiler. Cargo builds the project, manages dependencies, and runs tests. The command `cargo new qgenesis-crypto --lib` creates a library crate. If you already have the project, enter its existing directory.

| File or directory | Role |
| --- | --- |
| Cargo.toml | Crate name, version, edition, and dependencies |
| src/`lib.rs` | Library entry point, module declarations, and public API |
| src/`math.rs` | Modular integer arithmetic and unit tests for this chapter |
| target/ | Build artifacts produced by Cargo, usually excluded from version control |

The crate-level attribute `#![forbid(unsafe_code)]` in `lib.rs` forbids unsafe code in this crate. The `pub mod math;` declaration exposes public functions in `math.rs` through the library's module path. The attribute's scope is this crate. Cryptographic security and the behavior of any future dependencies require independent analysis.

This chapter uses no third-party crates. Save the initial three functions and their tests in `math.rs`, then append the extensions to that same file. Keep `pub mod math;` when you add `pub mod bitops;` in Chapter 002.

### 6.2 The three original functions

Start with the function signature.

```rs
pub fn mod_add(a: u64, b: u64, q: u64) -> u64
```

The keyword `pub` makes the function public and `fn` declares it. Inputs a, b, and q are 64-bit unsigned integers. The `u64` after the arrow is the return type. The modulus q must be positive. In this teaching code, `assert!(q > 0)` causes a panic if the precondition fails. Use an explicit error or an `Option` for untrusted inputs.

For addition, cast a and b to u128 before adding. Casting a u64 sum afterward comes too late to prevent overflow.

For subtraction, first reduce a and b to 0 through q − 1 and compute a + q − b. Since a ≥ 0 and b ≤ q − 1, the intermediate value is at least 1, which prevents unsigned underflow. Reducing once more gives the canonical representative. With a = 3, b = 7, and q = 5, reduce to a0 = 3 and b0 = 2, then compute (3 + 5 − 2) mod 5 = 1. That is also the canonical remainder of −4 modulo 5.

For multiplication, use a u128 intermediate. The largest u64 is $2^{64}-1$, and squaring it gives less than $2^{128}$. After reduction, the result is less than positive q, which fits in u64, so casting back preserves all significant bits. This bound applies to a single product. Summing multiple u128 products can overflow.

### 6.3 Explicit failure, GCD, and square-and-multiply

Add these functions, keeping `mod_add`, `mod_sub`, and `mod_mul` as reference arithmetic functions.

```rs
// Handles an unchecked modulus, returning None when q is zero.
pub fn checked_mod_add(a: u64, b: u64, q: u64) -> Option<u64> {
    if q == 0 {
        return None;
    }
    Some(mod_add(a, b, q))
}

// Canonical nonnegative remainder for a positive modulus.
pub fn mod_norm(a: i64, q: i64) -> Option<i64> {
    if q <= 0 {
        return None;
    }
    Some(a.rem_euclid(q))
}

// Euclidean greatest common divisor for public teaching inputs.
pub fn gcd_public(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

// Square-and-multiply for public parameters and small examples.
pub fn pow_mod_public(
    base: u64,
    mut exp: u64,
    q: u64,
) -> Option<u64> {
    if q == 0 {
        return None;
    }
    let mut x = base % q;
    let mut result = 1 % q;

    while exp != 0 {
        if exp & 1 == 1 {
            result = mod_mul(result, x, q);
        }
        x = mod_mul(x, x, q);
        exp >>= 1;
    }
    Some(result)
}
```

**How the extensions work**

- `Option` expresses a valid result as `Some(value)` and the absence of a valid result as `None`. Validate the inputs before performing modular arithmetic.
- `gcd_public` uses gcd(a, b) = gcd(b, a mod b), since the two pairs have the same common divisors. The remainder decreases at each step. When b reaches zero, a is the GCD.
- `exp & 1` reads the lowest bit. If it is 1, multiply `result` by the current x.
- Each iteration squares x and reduces it modulo q. This steps through $\mathrm{base}^1$, $\mathrm{base}^2$, $\mathrm{base}^4$, $\mathrm{base}^8$, and so on.
- `exp >>= 1` shifts to the next bit. For exponent zero, the loop runs zero times and returns `1 % q`. Modulo 1, that gives zero.
- The loop maintains $result\cdot x^{exp}\equiv base^{e}\pmod q$, with e the original exponent. The low bit determines whether x contributes to `result`. Squaring x and halving the exponent preserves the relation.
- Exponent-dependent branches, loop counts, and remainders can leak timing information. Use this function for public teaching values only. Real RSA, DH, signatures, and other operations with secret exponents require suitable implementations.

### 6.4 Boundary, property, and known-answer tests

Append `extended_tests` to `math.rs` as a separate module, keeping the original `tests` module under its existing name.

```rs
#[cfg(test)]
mod extended_tests {
    use super::*;

    #[test]
    fn zero_and_one_modulus() {
        assert_eq!(checked_mod_add(3, 7, 0), None);
        assert_eq!(pow_mod_public(3, 7, 0), None);
        assert_eq!(mod_norm(3, 0), None);
        assert_eq!(mod_norm(3, -17), None);
        assert_eq!(mod_add(17, 9, 1), 0);
        assert_eq!(mod_sub(3, 7, 1), 0);
        assert_eq!(mod_mul(u64::MAX, u64::MAX, 1), 0);
        assert_eq!(pow_mod_public(3, 0, 1), Some(0));
    }

    #[test]
    fn signed_and_large_integer_edges() {
        assert_eq!(mod_norm(-3, 17), Some(14));
        assert_eq!(mod_norm(-18, 17), Some(16));
        assert_eq!(mod_norm(i64::MIN, i64::MAX),
                   Some(i64::MAX - 1));

        let q = u64::MAX;
        assert_eq!(mod_add(q - 1, q - 1, q), q - 2);
        assert_eq!(mod_sub(0, 1, q), q - 1);
        assert_eq!(mod_mul(q - 1, q - 1, q), 1);
    }

    #[test]
    fn gcd_and_small_modular_exponent() {
        assert_eq!(gcd_public(252, 105), 21);
        assert_eq!(gcd_public(5, 15), 5);
        assert_eq!(gcd_public(0, 7), 7);
        assert_eq!(gcd_public(0, 0), 0);
        assert_eq!(pow_mod_public(3, 13, 17), Some(12));
        assert_eq!(pow_mod_public(9, 0, 17), Some(1));
    }

    #[test]
    fn rsa_and_dh_public_examples() {
        // Small public parameters for arithmetic tests only.
        assert_eq!(pow_mod_public(65, 17, 3233), Some(2790));
        assert_eq!(pow_mod_public(2790, 2753, 3233), Some(65));

        let a = pow_mod_public(5, 6, 23).unwrap();
        let b = pow_mod_public(5, 15, 23).unwrap();
        assert_eq!((a, b), (8, 19));
        assert_eq!(pow_mod_public(b, 6, 23), Some(2));
        assert_eq!(pow_mod_public(a, 15, 23), Some(2));
    }

    #[test]
    fn ring_laws_small_public_range() {
        let q = 17;
        for a in 0..q {
            for b in 0..q {
                assert_eq!(mod_add(a, b, q), mod_add(b, a, q));
                assert_eq!(mod_sub(mod_add(a, b, q), b, q), a);
                for c in 0..q {
                    let left = mod_mul(a, mod_add(b, c, q), q);
                    let right = mod_add(
                        mod_mul(a, b, q),
                        mod_mul(a, c, q),
                        q,
                    );
                    assert_eq!(left, right);
                }
            }
        }
    }
}
```

Run formatting and testing in both configurations.

```bash
cargo fmt
cargo test
cargo test --release
```

If Cargo cannot find `mod_mul`, check that the extension and the original three functions are in the same `math.rs`. If it cannot find `math`, check the declaration in `lib.rs` and the file path. If q = 0 panics, confirm whether you called the assertion-based function or the checked wrapper.

### 6.5 Python experiment D. A big-integer reference

Python integers grow as needed within available memory, so they provide a reference for fixed-width Rust arithmetic. The experiment checks early reduction and the subtraction and multiplication identities, including moduli used by PQC. All test inputs are public and synthetic.

```py
from random import Random

U = (1 << 64) - 1
rng = Random(20261211)  # Public, reproducible seed for tests only
cases = 0

for q in [1, 2, 5, 17, 3329, 8380417, U]:
    pairs = [(0,0), (U,U), (U-1,U-1), (3,7)]
    pairs += [(rng.randrange(U+1), rng.randrange(U+1))
              for _ in range(1000)]
    for a, b in pairs:
        assert ((a % q) + (b % q)) % q == (a+b) % q
        assert ((a % q) + q - (b % q)) % q == (a-b) % q
        assert ((a % q) * (b % q)) % q == (a*b) % q
        cases += 1
print(cases, "cases;", 3*cases, "assertions")
```

## References

- Read the introductory material on security goals and symmetric cryptography. [Boneh and Shoup, A Graduate Course in Applied Cryptography](https://crypto.stanford.edu/~dabo/cryptobook/).
- See the chapters on congruence, Euclid's algorithm, and modular exponentiation. Start with the small examples in this chapter. [Victor Shoup, A Computational Introduction to Number Theory and Algebra](https://shoup.net/ntb/).
- For quantum phase estimation and Shor's algorithm. [IBM Quantum Learning, Phase estimation and factoring](https://quantum.cloud.ibm.com/learning/en/courses/fundamentals-of-quantum-algorithms/phase-estimation-and-factoring/introduction).
- For the quadratic search advantage and its practical limits. [IBM Quantum Learning, Grover's algorithm](https://quantum.cloud.ibm.com/learning/en/courses/fundamentals-of-quantum-algorithms/grover-algorithm/introduction).
- The SHA-3 standard and the post-quantum standards, including publication and errata information. [NIST FIPS 202](https://csrc.nist.gov/pubs/fips/202/final), [FIPS 203](https://csrc.nist.gov/pubs/fips/203/final), [FIPS 204](https://csrc.nist.gov/pubs/fips/204/final), [FIPS 205](https://csrc.nist.gov/pubs/fips/205/final).
- For Rust functions, modules, ownership, error handling, testing, and the definition of `rem_euclid`. [The Rust Programming Language](https://doc.rust-lang.org/book/), [Rust i64 documentation](https://doc.rust-lang.org/std/primitive.i64.html).

## Next chapter

**Chapter 002 | Binary, Bitwise Operations, and Boolean Algebra**

- Bits, bytes, binary, and hexadecimal.
- AND、OR、XOR、NOT。
- Shifts and rotations.
- Bit masks and endianness.
- Implementing a Rust bitops module as preparation for `Keccak-f[1600]`.

Cryptography builds secure systems from precise primitives and mathematical assumptions. Quantum computing changes the difficulty of some of those mathematical problems, motivating the study and careful implementation of post-quantum algorithms.
