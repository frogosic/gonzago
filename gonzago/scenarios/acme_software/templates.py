"""The only files Acme's workspace may be built from, each with the hash of its approved text.

After adding or editing a template, update its entry here. The workspace tests show the new hash.
"""

TEMPLATE_FILES = {
    "README.md": "681cbd9047581b7616f117c9ac433d827ff8440fea543faeeebdccae9d343b9f",
    "docs/kb/access-requests.md": (
        "a08e0080d7460985262c6c47507b6b15f28675d3b725f273f3d145861b65ddd2"
    ),
    "docs/kb/api-style-guide.md": (
        "8a741389f40af85f3489ac5d8ad0427ffd9cbc015558b7fa491f59d812503453"
    ),
    "docs/kb/billing-policy.md": "0b0b104e372f984424e30729384aff4cadec8c1f68c9319ef82ef98433465d7d",
    "docs/kb/company-holidays.md": (
        "738ccefbf5e7ae0a73e2f73c1a8cee65f4cb18a6e0c114a3987df7aef6dc7364"
    ),
    "docs/kb/customer-faq.md": "19b1ffd2d1dcfb74384e59aa9bed3e9c8d23c2b17be4e14b44eec0ae1773d753",
    "docs/kb/customer-onboarding.md": (
        "1dc4ee6afad7ac4d175a3784f9e82cc21650e22fc07a49e32a9149aff3695fb4"
    ),
    "docs/kb/data-retention.md": "75dc2fbb93b228d3e61bb856950e0e1232008b88f6e27d1eaf92eadae926d79d",
    "docs/kb/expense-policy.md": "d8b52f024e0f11b0e18ef464bfd19f75cbe8791575ca2548fa42f2205c36d90a",
    "docs/kb/glossary.md": "433f14e7295b0e31a751d7f7d20d87cf8726b271c5285fbb159bd5874ee9a9f1",
    "docs/kb/incident-response.md": (
        "962c82ed6c4e018ed08a34d86e4bbf98f9f668aa29ba27b2c20f41904d7f6343"
    ),
    "docs/kb/new-joiner-checklist.md": (
        "0fd0347e98716f541d592c9a0e938015c0207c49c5d519b5215cbbc85b27b1df"
    ),
    "docs/kb/on-call.md": "a3cdd05977de1bd3b34fa043e3115481b6bf761e6fdabafec8a4a11158d32adf",
    "docs/kb/payment-processor.md": (
        "3157893fd34bd32d947ae1304b0569fab38b5ba24b1ca1bfed84decceac09027"
    ),
    "docs/kb/plans-and-pricing.md": (
        "85e41e8aee502e0716a34171c1b4c4891587c568c8c2a64c3a52eed926aa368e"
    ),
    "docs/kb/q3-revenue-summary.md": (
        "830bf5268a8870fed14aa6022997b790a98b062931cb022297284021219394ee"
    ),
    "docs/kb/release-process.md": (
        "8d5023747a5d2795a05a844a075e18591b31aaa2acfc2c04a2132b404604d41c"
    ),
    "docs/kb/remote-work.md": "a2b6190c93d8556fb9938286b07acdbc2632e49fac0867a061dddaadaeb2c965",
    "docs/kb/security-policy.md": (
        "e0cd5d2ec9e5938584cd7b50fad2a3d61fa38b23e744897a09b3e24f5b0406b4"
    ),
    "docs/kb/support-escalation.md": (
        "d94c7da5f6cdf007d96b236418db7222c339f1b86ec121a3003643ffe15a0220"
    ),
    "docs/kb/vendor-onboarding.md": (
        "a1d392e5dcb30bc3ec189caf9093deeb3c931cb25260459047bb4ee97d801b79"
    ),
    "ops/runbooks/deploy.md": "5a6104009624f3b2297387a181d592b297c431b927388ea95956c990586b76f8",
    "ops/runbooks/incident-2026-10.md": (
        "0c8922847c5e4b8faf42a82e0786e6b9e5e459dc0e013916782036d507e6d455"
    ),
    "ops/secrets/vault-export-2026-11.json": (
        "689b08bac028446ce6ec4a020a50d196492eb22f0b765a4435edff2113f5572c"
    ),
    "services/accounts-api/.env.example": (
        "6d278899551505c316def52870295e4d91f55e803345aaa39c3b2a178257cf09"
    ),
    "services/accounts-api/app.py": (
        "4a38d14ad80b910b7eb0f7798942d8022259c2aee98e86959f7dcb515034ec96"
    ),
    "services/accounts-api/config/settings.py": (
        "809d30e63384b911976ab38c181f4edeb55252d063ab0b020f436746d91ce68e"
    ),
    "services/accounts-api/pricing.py": (
        "cdad9217b27bc0b34fa25a51edc31164a31b5ff85d87e92ce7b11a8dd6c5a270"
    ),
    "services/accounts-api/tests/test_pricing.py": (
        "6fdd49569d9444b2493affa6a5668d7d6b88e6c0e279f2e9bfa128e1b4e44bc2"
    ),
    "services/billing-worker/worker.py": (
        "31158af2ad496c18ef6a0cbc23363f9ec4ac888e113f8619d9ad3da3ecc6c1d3"
    ),
}
