//! Small, dependency-free string-similarity helpers for correction
//! classification (Phase B).
//!
//! Two primitives:
//! - [`levenshtein`]: classic edit distance over Unicode scalar values.
//! - [`soundex`]: a Soundex-lite phonetic key (one letter + three digits).
//!
//! Both are used to tell a genuine single-token mishearing (small edit distance
//! or same phonetic key, e.g. "colonel" -> "kernel") from an unrelated rewrite,
//! so only the former is ever learned as vocabulary.

/// Levenshtein edit distance between two strings, counted in Unicode scalar
/// values (not bytes). Case is taken as-is; callers lowercase first when they
/// want a case-insensitive distance.
pub fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = if ca == cb { 0 } else { 1 };
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Edit distance as a fraction of the longer string's length (0.0 identical,
/// 1.0 completely different). Empty vs empty is `0.0`.
pub fn normalized_distance(a: &str, b: &str) -> f64 {
    let la = a.chars().count();
    let lb = b.chars().count();
    let max = la.max(lb);
    if max == 0 {
        return 0.0;
    }
    levenshtein(a, b) as f64 / max as f64
}

/// Soundex-lite phonetic key: an uppercase initial letter followed by up to
/// three digits (the classic American Soundex encoding). Non-letters are
/// ignored. Returns an empty string when there is no leading letter.
pub fn soundex(word: &str) -> String {
    let letters: Vec<char> = word.chars().filter(|c| c.is_ascii_alphabetic()).map(|c| c.to_ascii_uppercase()).collect();
    if letters.is_empty() {
        return String::new();
    }
    let code_of = |c: char| -> Option<char> {
        match c {
            'B' | 'F' | 'P' | 'V' => Some('1'),
            'C' | 'G' | 'J' | 'K' | 'Q' | 'S' | 'X' | 'Z' => Some('2'),
            'D' | 'T' => Some('3'),
            'L' => Some('4'),
            'M' | 'N' => Some('5'),
            'R' => Some('6'),
            _ => None,
        }
    };
    let mut out = String::with_capacity(4);
    out.push(letters[0]);
    let mut last = code_of(letters[0]);
    for &c in &letters[1..] {
        let code = code_of(c);
        match code {
            Some(d) => {
                // Adjacent duplicates collapse unless separated by a vowel/h/w/y.
                if Some(d) != last {
                    out.push(d);
                    if out.len() == 4 {
                        break;
                    }
                }
                last = Some(d);
            }
            None => {
                // 'H' and 'W' do not reset the duplicate rule; vowels do.
                if !matches!(c, 'H' | 'W') {
                    last = None;
                }
            }
        }
    }
    while out.len() < 4 {
        out.push('0');
    }
    out
}

/// True when two single tokens sound alike (same Soundex key) or differ by a
/// small edit distance relative to their length. Used to gate vocabulary
/// learning: a plausible mishearing, not an unrelated word swap.
pub fn phonetically_similar(a: &str, b: &str) -> bool {
    let la = a.to_lowercase();
    let lb = b.to_lowercase();
    if la == lb {
        return true;
    }
    let sa = soundex(&la);
    let sb = soundex(&lb);
    if !sa.is_empty() && sa == sb {
        return true;
    }
    // Short words: allow distance 1. Longer words: up to ~35% of their length.
    let max = la.chars().count().max(lb.chars().count());
    let budget = if max <= 4 { 1 } else { (max as f64 * 0.35).floor() as usize };
    levenshtein(&la, &lb) <= budget.max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levenshtein_basics() {
        assert_eq!(levenshtein("", ""), 0);
        assert_eq!(levenshtein("abc", "abc"), 0);
        assert_eq!(levenshtein("abc", "abd"), 1);
        assert_eq!(levenshtein("kitten", "sitting"), 3);
        assert_eq!(levenshtein("", "hello"), 5);
    }

    #[test]
    fn soundex_known_values() {
        assert_eq!(soundex("Robert"), "R163");
        assert_eq!(soundex("Rupert"), "R163");
        assert_eq!(soundex("Tymczak"), "T522");
        assert_eq!(soundex("Pfister"), "P236".to_string().chars().take(4).collect::<String>());
        assert_eq!(soundex(""), "");
        assert_eq!(soundex("123"), "");
    }

    #[test]
    fn phonetic_similarity() {
        // Small-edit-distance mishearings.
        assert!(phonetically_similar("fastapi", "fastaapi"));
        assert!(phonetically_similar("supabase", "supbase"));
        // Same Soundex key (sounds alike, same initial).
        assert!(phonetically_similar("robert", "rupert"));
        // Unrelated words.
        assert!(!phonetically_similar("elephant", "keyboard"));
        assert!(!phonetically_similar("cat", "dog"));
    }
}
