use std::fs;
use std::path::Path;

pub const BASE_ADDR: u64 = 0x40000;

pub struct OleanBuilder(pub Vec<u8>);

impl OleanBuilder {
    pub fn new() -> Self {
        let mut b = vec![0; 96];
        b[..6].copy_from_slice(b"olean\x02");
        b[7..13].copy_from_slice(b"4.36.0");
        b[40..80].fill(b'a');
        b[80..88].copy_from_slice(&BASE_ADDR.to_le_bytes());
        Self(b)
    }

    pub fn at(&self) -> u64 {
        BASE_ADDR + self.0.len() as u64
    }

    pub fn ctor(&mut self, tag: u8, fields: &[u64], scalars: &[u8]) -> u64 {
        let at = self.at();
        let n = (8 + fields.len() * 8 + scalars.len()).next_multiple_of(8);
        self.0
            .extend([0, 0, 0, 0, n as u8, 0, fields.len() as u8, tag]);
        for &p in fields {
            self.0.extend(p.to_le_bytes());
        }
        self.0.extend(scalars);
        self.0.resize(self.0.len().next_multiple_of(8), 0);
        at
    }

    pub fn string(&mut self, s: &str) -> u64 {
        let at = self.at();
        self.0.extend([0, 0, 0, 0, 1, 0, 0, 249]);
        let n = s.len() as u64 + 1;
        for k in [n, n, s.chars().count() as u64] {
            self.0.extend(k.to_le_bytes());
        }
        self.0.extend(s.as_bytes());
        self.0.push(0);
        self.0.resize(self.0.len().next_multiple_of(8), 0);
        at
    }

    pub fn name(&mut self, segs: impl IntoIterator<Item = impl AsRef<str>>) -> u64 {
        let mut p = 1;
        for seg in segs {
            let s = self.string(seg.as_ref());
            p = self.ctor(1, &[p, s], &[0; 8]);
        }
        p
    }

    pub fn array(&mut self, fields: &[u64]) -> u64 {
        let p = self.at();
        let n = fields.len() as u64;
        self.0.extend([0, 0, 0, 0, 1, 0, 0, 246]);
        self.0.extend(n.to_le_bytes());
        self.0.extend(n.to_le_bytes());
        for &v in fields {
            self.0.extend(v.to_le_bytes());
        }
        p
    }

    pub fn build_axioms_module<'a>(
        imports: &[&str],
        axioms: impl IntoIterator<Item = (&'a str, Option<&'a str>)>,
    ) -> Vec<u8> {
        let mut b = Self::new();
        let mut items = Vec::new();
        for imp in imports {
            let n = b.name(imp.split('.'));
            items.push(b.ctor(0, &[n], &[0, 1, 0]));
        }
        let imports = b.array(&items);
        let sort = b.ctor(3, &[1], &[0; 8]); // Sort 0 (Prop)
        let mut names_vec = Vec::new();
        let mut consts_vec = Vec::new();
        for (ax, predicate) in axioms {
            let name = b.name(ax.split('.'));
            let ty = if let Some(predicate) = predicate {
                let predicate = b.name(predicate.split('.'));
                b.ctor(4, &[predicate, 1], &[0; 8])
            } else {
                sort
            };
            let common = b.ctor(0, &[name, 1, ty], &[]);
            let val = b.ctor(0, &[common], &[0]); // AxiomVal { is_unsafe: false }
            let wrapper = b.ctor(0, &[val], &[]);
            names_vec.push(name);
            consts_vec.push(wrapper);
        }
        let names = b.array(&names_vec);
        let constants = b.array(&consts_vec);
        let empty = b.array(&[]);
        let root = b.ctor(0, &[imports, names, constants, empty, empty], &[1]);
        b.0[88..96].copy_from_slice(&root.to_le_bytes());
        b.0
    }
}

pub fn write_olean(root: &Path, module: &str, imports: &[&str], axiom_name: &str) {
    write_olean_axioms(root, module, imports, &[axiom_name]);
}

pub fn write_olean_axioms(root: &Path, module: &str, imports: &[&str], axiom_names: &[&str]) {
    let mut path = root.to_path_buf();
    for seg in module.split('.') {
        path.push(seg);
    }
    path.set_extension("olean");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(
        path,
        OleanBuilder::build_axioms_module(imports, axiom_names.iter().map(|&name| (name, None))),
    )
    .unwrap();
}
