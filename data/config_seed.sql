-- Sample configuration data for the fictional insurer Northwind Mutual.
-- Mirrors the product documents in data/docs.

CREATE TABLE products (
    code TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    line_of_business TEXT NOT NULL,
    status TEXT NOT NULL,          -- design | uat | live
    launch_date TEXT
);

CREATE TABLE coverages (
    product_code TEXT NOT NULL REFERENCES products(code),
    coverage_code TEXT NOT NULL,
    name TEXT NOT NULL,
    limit_desc TEXT NOT NULL,
    deductible_inr INTEGER NOT NULL,
    optional INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (product_code, coverage_code)
);

CREATE TABLE rating_factors (
    product_code TEXT NOT NULL REFERENCES products(code),
    factor TEXT NOT NULL,
    band TEXT NOT NULL,
    value REAL NOT NULL
);

CREATE TABLE config_items (
    id TEXT PRIMARY KEY,
    product_code TEXT NOT NULL REFERENCES products(code),
    area TEXT NOT NULL,
    item TEXT NOT NULL,
    status TEXT NOT NULL,          -- todo | in_progress | blocked | done
    owner TEXT NOT NULL,
    note TEXT
);

INSERT INTO products VALUES
 ('MPC01', 'Private Car Insurance', 'motor', 'live', '2026-04-01'),
 ('HCT01', 'Home Contents Insurance', 'property', 'uat', NULL),
 ('CMV02', 'Commercial Vehicle Insurance', 'motor', 'design', NULL);

INSERT INTO coverages VALUES
 ('MPC01', 'TPBI', 'Third-party bodily injury', 'Unlimited', 0, 0),
 ('MPC01', 'TPPD', 'Third-party property damage', 'INR 7,50,000', 0, 0),
 ('MPC01', 'OD', 'Own damage', 'Insured declared value', 2000, 0),
 ('MPC01', 'PAOD', 'Personal accident for owner-driver', 'INR 15,00,000', 0, 0),
 ('MPC01', 'RSA', 'Roadside assistance', '4 call-outs per policy year', 0, 1),
 ('HCT01', 'FIRE', 'Fire and allied perils', '100% of sum insured', 2500, 0),
 ('HCT01', 'BURG', 'Burglary and theft', '50% of sum insured', 5000, 0),
 ('HCT01', 'AD', 'Accidental damage', 'INR 1,00,000 per policy year', 1000, 1),
 ('HCT01', 'PEQ', 'Portable equipment', 'INR 25,000 per item', 1000, 1);

INSERT INTO rating_factors VALUES
 ('MPC01', 'driver_age', '21-24', 1.35),
 ('MPC01', 'driver_age', '25-29', 1.15),
 ('MPC01', 'driver_age', '30-59', 1.00),
 ('MPC01', 'driver_age', '60-70', 1.10),
 ('MPC01', 'driver_age', '71-80', 1.30),
 ('MPC01', 'city_zone', 'A', 1.10),
 ('MPC01', 'city_zone', 'B', 1.00);

INSERT INTO config_items VALUES
 ('CFG-101', 'MPC01', 'rating', 'NCB table loaded', 'done', 'A. Verma', NULL),
 ('CFG-104', 'MPC01', 'rules', 'Free-look period as product rule', 'done', 'S. Iyer', 'See decision D-033'),
 ('CFG-110', 'MPC01', 'integration', 'claim.created event to claims system', 'in_progress', 'K. Nair', 'Timeout handling pending'),
 ('CFG-117', 'HCT01', 'rules', 'Burglary unoccupancy exclusion', 'in_progress', 'R. Mehta', NULL),
 ('CFG-122', 'HCT01', 'forms', 'Policy schedule template', 'blocked', 'P. Das', 'Waiting for legal sign-off on wording'),
 ('CFG-130', 'CMV02', 'product', 'Coverage list', 'todo', 'A. Verma', NULL);
