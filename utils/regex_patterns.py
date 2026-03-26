"""
Centralized regex patterns, skill taxonomy, and keyword databases.
All patterns are pre-compiled for performance.
"""
import re
from typing import Dict, List, Set, Tuple


# ═══════════════════════════════════════════════════════════════════════════
#  CONTACT INFORMATION PATTERNS
# ═══════════════════════════════════════════════════════════════════════════

EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"
)

PHONE_PATTERN = re.compile(
    r"(?:"
    r"(?:\+|00)\d{1,3}[\s.-]?"
    r")?"
    r"(?:\(?\d{1,4}\)?[\s.-]?)?"
    r"\d{3,5}[\s.-]?\d{3,5}"
    r"(?:[\s.-]?\d{1,5})?"
)

LINKEDIN_PATTERN = re.compile(
    r"(?:https?://)?(?:www\.)?linkedin\.com/(?:in|pub)/[\w-]+/?", re.IGNORECASE
)

GITHUB_PATTERN = re.compile(
    r"(?:https?://)?(?:www\.)?github\.com/[\w-]+/?", re.IGNORECASE
)

PORTFOLIO_URL_PATTERN = re.compile(
    r"https?://[A-Za-z0-9.-]+\.[a-z]{2,}(?:/[\w.~:/?#\[\]@!$&'()*+,;=-]*)?",
    re.IGNORECASE,
)

# ═══════════════════════════════════════════════════════════════════════════
#  DATE PATTERNS
# ═══════════════════════════════════════════════════════════════════════════

_MONTHS = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)

YEAR_RANGE_PATTERN = re.compile(
    r"(?:"
    rf"(?:{_MONTHS})\.?\s*(?:19|20)\d{{2}}"
    r"\s*[-–—~]+\s*"
    r"(?:"
    rf"(?:{_MONTHS})\.?\s*(?:19|20)\d{{2}}"
    r"|Present|Current|Now|Ongoing|Till\s+Date|Till\s+Now|Today"
    r")"
    r"|"
    r"(?:19|20)\d{2}\s*[-–—~]+\s*"
    r"(?:(?:19|20)\d{2}|Present|Current|Now|Ongoing|Till\s+Date|Till\s+Now|Today)"
    r")",
    re.IGNORECASE,
)

MONTH_YEAR_PATTERN = re.compile(
    rf"(?:{_MONTHS})\.?\s*(?:19|20)\d{{2}}", re.IGNORECASE
)

YEAR_PATTERN = re.compile(r"(?:19|20)\d{2}")

# ═══════════════════════════════════════════════════════════════════════════
#  DEGREE PATTERNS
# ═══════════════════════════════════════════════════════════════════════════

DEGREE_PATTERN = re.compile(
    r"(?:"
    r"(?:Bachelor|Master|Doctor)(?:'?s)?\s+(?:of\s+)?"
    r"(?:Science|Arts|Engineering|Technology|Business|Commerce|"
    r"Laws?|Medicine|Philosophy|Education|Fine\s+Arts|"
    r"Computer\s+(?:Science|Applications?|Engineering)|"
    r"Information\s+Technology|Data\s+Science|"
    r"Electrical\s+Engineering|Mechanical\s+Engineering|"
    r"Civil\s+Engineering|Chemical\s+Engineering)"
    r"|"
    r"(?:Ph\.?D|"
    r"M\.?(?:S|A|E|Tech|B\.?A|C\.?A|Sc|Phil|Des|Arch|Ed|F\.?A)|"
    r"B\.?(?:S|A|E|Tech|B\.?A|C\.?A|Sc|Com|Arch|Des|Pharm|Ed|F\.?A)|"
    r"M\.?B\.?B\.?S|L\.?L\.?B|L\.?L\.?M|M\.?D|D\.?M)"
    r"(?:\s*\([^)]+\))?"
    r"|"
    r"(?:Diploma|Certificate|Associate(?:'?s)?)\s+(?:in|of)\s+\S+"
    r"|"
    r"(?:High\s+School\s+Diploma|GED|"
    r"Licenciatura|Laurea|Diplôme|Abitur|Baccalauréat)"
    r")",
    re.IGNORECASE,
)

VALID_DEGREE_PATTERN = re.compile(
    r"(?:"
    r"Bachelor(?:'?s)?(?:\s+of\s+\w+)?"
    r"|Master(?:'?s)?(?:\s+of\s+\w+)?"
    r"|Doctor(?:ate)?(?:\s+of\s+\w+)?"
    r"|Ph\.?D\.?"
    r"|B\.?\s?(?:Tech|\.?E|\.?S\.?c?|\.?A|\.?Com|\.?B\.?A|\.?Arch|\.?Des|\.?Pharm|\.?Ed|\.?Sc|\.?F\.?A)"
    r"|M\.?\s?(?:Tech|\.?E|\.?S\.?c?|\.?A|\.?Com|\.?B\.?A|\.?Phil|\.?Ed|\.?Sc|\.?C\.?A|\.?Des|\.?F\.?A)"
    r"|B\.?C\.?A|M\.?C\.?A|B\.?B\.?A|M\.?B\.?A"
    r"|LLB|LL\.?M|D\.?M|M\.?D"
    r"|Diploma|Associate(?:'?s)?"
    r"|(?:10|12)(?:th|TH)\s*(?:Grade|Standard|Class|Board)?"
    r"|(?:X|XII|HSC|SSC|CBSE|ICSE|ISC)\s*(?:Board)?"
    r"|Intermediate|High\s+School|Secondary"
    r"|Licenciatura|Laurea|Diplôme|Abitur|Baccalauréat"
    r")",
    re.IGNORECASE,
)

GPA_PATTERN = re.compile(
    r"(?:CGPA|GPA|CPI|SPI|Percentage|Marks?|Grade)\s*[:\-–]?\s*"
    r"(\d{1,2}(?:\.\d{1,2})?)\s*(?:/\s*(?:10|100|4(?:\.0)?))?"
    r"|(\d{1,2}(?:\.\d{1,2})?)\s*/\s*(?:10|100|4(?:\.0)?)"
    r"|(\d{2,3})(?:\s*%)",
    re.IGNORECASE,
)

GARBAGE_DEGREE_TOKENS: Set[str] = {
    "ms", "ba", "ma", "bs", "be", "me", "ca", "cs", "it", "ai",
    "er", "mr", "dr", "sr", "jr", "ii", "iii", "iv",
}

# ═══════════════════════════════════════════════════════════════════════════
#  SKILL DATABASE  (160+ skills)
# ═══════════════════════════════════════════════════════════════════════════

SKILL_LIST: List[str] = [
    # ── Programming Languages ──
    "Python", "JavaScript", "Java", "C++", "C#", "C", "Go", "TypeScript",
    "Ruby", "PHP", "Swift", "Kotlin", "Rust", "Scala", "R", "MATLAB",
    "Perl", "Dart", "Lua", "Haskell", "Objective-C", "Shell Scripting",
    "Elixir", "Clojure", "Groovy", "F#", "Julia", "Assembly",
    # ── Frontend ──
    "React", "Angular", "Vue.js", "HTML", "CSS", "SCSS", "SASS",
    "jQuery", "Bootstrap", "Tailwind CSS", "Next.js", "Nuxt.js", "Svelte",
    "Redux", "Webpack", "Vite", "Gatsby", "Ember.js", "Backbone.js",
    "Material UI", "Chakra UI", "Ant Design", "Styled Components",
    # ── Backend ──
    "Node.js", "Express.js", "Django", "Flask", "FastAPI", "Spring Boot",
    "Spring", "ASP.NET", "Ruby on Rails", "Laravel", "Symfony", "NestJS",
    "Gin", "Fiber", "Koa", "Hapi",
    # ── Databases ──
    "SQL", "PostgreSQL", "MySQL", "MongoDB", "Redis", "SQLite", "Oracle",
    "Microsoft SQL Server", "Cassandra", "DynamoDB", "Elasticsearch",
    "MariaDB", "Firebase", "Supabase", "Neo4j", "CouchDB", "InfluxDB",
    # ── ORM / DB Tools ──
    "Prisma", "Sequelize", "SQLAlchemy", "Hibernate", "TypeORM", "Mongoose",
    "Drizzle", "Knex.js",
    # ── DevOps & Cloud ──
    "Docker", "Kubernetes", "AWS", "Azure", "Google Cloud", "GCP",
    "Terraform", "Ansible", "Jenkins", "GitLab CI", "GitHub Actions",
    "CircleCI", "Travis CI", "Nginx", "Apache", "Heroku", "Vercel",
    "Netlify", "DigitalOcean", "Cloudflare", "ArgoCD", "Argo CD",
    "Prometheus", "Grafana", "Datadog", "New Relic", "Vagrant",
    # ── Data Science & ML ──
    "TensorFlow", "PyTorch", "Scikit-learn", "Pandas", "NumPy", "Keras",
    "Machine Learning", "Deep Learning", "NLP",
    "Natural Language Processing", "Computer Vision",
    "Data Analysis", "Data Science", "Statistics",
    "OpenCV", "Matplotlib", "Seaborn", "SciPy",
    "Hugging Face", "LangChain", "RAG", "spaCy", "NLTK",
    "XGBoost", "LightGBM", "YOLO", "Stable Diffusion",
    # ── Big Data ──
    "Hadoop", "Spark", "Apache Spark", "Apache Kafka", "Kafka",
    "Airflow", "Hive", "Snowflake", "Databricks", "dbt",
    # ── Realtime / Media ──
    "WebRTC", "WebSocket", "Socket.IO",
    # ── Visualization ──
    "Chart.js", "Leaflet.js", "D3.js", "Plotly", "Tableau", "Power BI",
    # ── Developer Tools ──
    "VS Code", "Neovim", "Vim", "IntelliJ", "Eclipse", "Xcode",
    "Android Studio", "Postman", "Insomnia",
    # ── AI / LLM ──
    "OpenAI", "Gemini AI", "LangChain",
    # ── Tools & Methodologies ──
    "Git", "GitHub", "GitLab", "Bitbucket", "Jira", "Confluence",
    "Linux", "Unix", "Bash", "Shell", "Agile", "Scrum", "Kanban",
    "REST API", "GraphQL", "gRPC",
    "Microservices", "CI/CD",
    "Test-Driven Development", "TDD",
    "Object-Oriented Programming", "OOP",
    "Design Patterns", "System Design",
    "WebSocket", "OAuth",
    # ── Mobile ──
    "React Native", "Flutter", "iOS", "Android", "Xamarin",
    "SwiftUI", "Jetpack Compose", "Ionic", "Capacitor",
    # ── Testing ──
    "Jest", "Mocha", "Cypress", "Selenium", "Pytest", "JUnit",
    "Playwright", "Vitest", "Testing Library", "Enzyme",
    # ── CMS / eCommerce ──
    "WordPress", "Shopify", "Salesforce", "SAP", "Contentful",
    "Sanity", "Strapi", "Magento",
    # ── Design ──
    "Photoshop", "Figma", "Sketch", "Adobe XD", "Canva", "Illustrator",
    "After Effects", "Premiere Pro", "Blender",
    # ── Data / Analytics ──
    "Excel", "VBA", "Google Analytics", "Mixpanel", "Amplitude",
    "Looker", "Metabase", "Superset",
    # ── Networking / Security ──
    "TCP/IP", "DNS", "SSL/TLS", "JWT",
    "Penetration Testing", "Cybersecurity", "OWASP",
    "Wireshark", "Nmap", "Burp Suite",
    # ── Messaging ──
    "RabbitMQ", "NATS", "ZeroMQ",
    # ── Misc ──
    "Pipecat", "Y.js", "tldraw", "Leaflet",
    "Three.js", "Unity", "Unreal Engine",
    "AutoCAD", "SolidWorks", "CATIA",
    "LaTeX", "Markdown",
]

SKILL_ALIASES: Dict[str, List[str]] = {
    "React": ["reactjs", "react.js", "react js"],
    "Vue.js": ["vue", "vuejs", "vue js"],
    "Node.js": ["node", "nodejs", "node js", "node-js"],
    "Express.js": ["express", "expressjs", "express js"],
    "Next.js": ["nextjs", "next js"],
    "Nuxt.js": ["nuxtjs", "nuxt js"],
    "PostgreSQL": ["postgres", "postgre sql", "psql"],
    "MongoDB": ["mongo"],
    "Kubernetes": ["k8s", "kube", "microk8s"],
    "AWS": ["amazon web services", "aws ec2", "amazon aws"],
    "GCP": ["google cloud platform"],
    "Azure": ["microsoft azure", "azure cloud"],
    "Machine Learning": ["ml"],
    "Deep Learning": ["dl"],
    "Natural Language Processing": ["nlp"],
    "Computer Vision": ["cv"],
    "CSS": ["css3", "cascading style sheets"],
    "HTML": ["html5", "hypertext markup language"],
    "JavaScript": ["js", "es6", "es2015", "ecmascript"],
    "TypeScript": ["ts"],
    "Python": ["py", "python3"],
    "C++": ["cpp", "c plus plus", "c/c++"],
    "C#": ["csharp", "c sharp"],
    "Go": ["golang", "go lang"],
    "Ruby on Rails": ["rails", "ror"],
    "React Native": ["react-native"],
    "Tailwind CSS": ["tailwind", "tailwindcss"],
    "REST API": ["restful", "restful api", "rest apis"],
    "CI/CD": ["cicd", "ci cd", "continuous integration"],
    "Docker": ["docker compose", "docker-compose"],
    "SQL": ["structured query language"],
    "Git": ["git version control"],
    "Scikit-learn": ["sklearn", "scikit learn"],
    "Apache Kafka": ["kafka"],
    "Apache Spark": ["spark", "pyspark"],
    "JWT": ["json web token", "json web tokens"],
    "OAuth": ["oauth2", "oauth 2.0"],
    "Spring Boot": ["springboot"],
    "Test-Driven Development": ["tdd"],
    "Object-Oriented Programming": ["oop"],
    "Microservices": ["micro services", "micro-services"],
    "SQLAlchemy": ["sqlalchemy", "sql alchemy"],
    "Firebase": ["google firebase"],
    "Selenium": ["selenium webdriver"],
    "Prisma": ["prisma orm"],
    "Mongoose": ["mongoose odm"],
    "Sequelize": ["sequelize orm"],
    "Figma": ["figma design"],
    "spaCy": ["spacy"],
    "NLTK": ["nltk", "natural language toolkit"],
    "FastAPI": ["fast api", "fastapi"],
    "WebRTC": ["web rtc", "webrtc"],
    "Chart.js": ["chartjs", "chart js"],
    "Leaflet.js": ["leafletjs", "leaflet js"],
    "OpenAI": ["open ai", "openai"],
    "Gemini AI": ["gemini ai", "gemini"],
    "VS Code": ["vscode", "vs code", "visual studio code"],
    "D3.js": ["d3js", "d3 js", "d3"],
    "Y.js": ["yjs", "y js"],
    "tldraw": ["tl draw"],
    "Socket.IO": ["socket io", "socketio"],
    "Three.js": ["threejs", "three js"],
    "Argo CD": ["argocd", "argo cd"],
    "Material UI": ["mui", "material-ui", "material ui"],
    "Chakra UI": ["chakra", "chakra ui"],
    "Styled Components": ["styled-components"],
    "Knex.js": ["knexjs", "knex"],
    "Drizzle": ["drizzle orm"],
    "Playwright": ["playwright"],
    "Vitest": ["vitest"],
    "MySQL": ["my sql"],
    "GraphQL": ["graph ql"],
    "TensorFlow": ["tensor flow"],
    "Flutter": ["flutter sdk"],
    "Ionic": ["ionic framework"],
    "RAG": [
        "retrieval-augmented generation",
        "retrieval augmented generation",
        "retrieval augmented",
    ],
}

SHORT_SKILLS: Set[str] = {"C", "R", "Go"}

SHORT_SKILL_CONTEXT: Dict[str, re.Pattern] = {
    "C": re.compile(
        r"\b(?:"
        r"C\s*(?:programming|language|code|compiler)"
        r"|(?:programm(?:ed|ing)|coded|written|develop(?:ed|ing)?)\s+(?:in\s+)?C\b"
        r"|C\s*/\s*C\+\+"
        r"|\bC\s*,\s*C\+\+"
        r"|\bC\b(?:\s*,\s*(?:C\+\+|Java|Python|Go|Rust))"
        r"|(?:C\+\+|Java|Python|Go|Rust)\s*,\s*C\b"
        r"|Languages?\s*:.*\bC\b"
        r")",
        re.IGNORECASE,
    ),
    "R": re.compile(
        r"\b(?:"
        r"R\s*(?:programming|language|studio|shiny|markdown)"
        r"|(?:programm(?:ed|ing)|coded|written)\s+(?:in\s+)?R\b"
        r"|(?:Python|MATLAB|SAS|SPSS)\s*(?:,|/|and)\s*R\b"
        r"|R\s*(?:,|/|and)\s*(?:Python|MATLAB|SAS|SPSS)"
        r"|Languages?\s*:.*\bR\b"
        r")",
        re.IGNORECASE,
    ),
    "Go": re.compile(
        r"\b(?:"
        r"Go(?:lang)\b"
        r"|Go\s+(?:programming|language)"
        r"|(?:Python|Java|Rust|C\+\+)\s*(?:,|/|and)\s*Go\b"
        r"|Go\s*(?:,|/|and)\s*(?:Python|Java|Rust|C\+\+)"
        r"|Languages?\s*:.*\bGo\b"
        r")",
        re.IGNORECASE,
    ),
}

# ═══════════════════════════════════════════════════════════════════════════
#  SKILL CATEGORIES
# ═══════════════════════════════════════════════════════════════════════════

SKILL_CATEGORIES: Dict[str, Set[str]] = {
    "languages": {
        "python", "javascript", "java", "c++", "c#", "c", "go",
        "typescript", "ruby", "php", "swift", "kotlin", "rust",
        "scala", "r", "matlab", "perl", "dart", "lua", "haskell",
        "elixir", "clojure", "groovy", "f#", "julia", "assembly",
    },
    "frontend": {
        "react", "angular", "vue.js", "html", "css", "bootstrap",
        "tailwind css", "svelte", "next.js", "nuxt.js", "redux",
        "webpack", "vite", "gatsby", "scss", "sass", "jquery",
        "ember.js", "backbone.js", "material ui", "chakra ui",
        "ant design", "styled components",
    },
    "backend": {
        "node.js", "django", "flask", "fastapi", "spring boot",
        "express.js", "laravel", "nestjs", "asp.net", "gin", "fiber",
        "ruby on rails", "spring", "symfony", "koa", "hapi",
    },
    "databases": {
        "postgresql", "mysql", "mongodb", "redis", "sqlite",
        "oracle", "cassandra", "dynamodb", "elasticsearch",
        "firebase", "supabase", "neo4j", "sql", "prisma",
        "sequelize", "sqlalchemy", "mongoose", "mariadb", "couchdb",
        "influxdb", "drizzle", "typeorm",
    },
    "devops": {
        "docker", "kubernetes", "aws", "azure", "gcp", "google cloud",
        "jenkins", "terraform", "ansible", "nginx", "apache",
        "ci/cd", "heroku", "vercel", "netlify",
        "github actions", "gitlab ci", "circleci", "travis ci",
        "digitalocean", "cloudflare", "argo cd", "argocd",
        "prometheus", "grafana", "datadog", "vagrant",
    },
    "data_science": {
        "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy",
        "keras", "machine learning", "deep learning", "nlp",
        "natural language processing", "computer vision",
        "data analysis", "data science", "statistics",
        "opencv", "matplotlib", "seaborn", "scipy",
        "hadoop", "spark", "apache spark", "apache kafka",
        "xgboost", "lightgbm", "yolo",
    },
    "mobile": {
        "react native", "flutter", "ios", "android",
        "xamarin", "swiftui", "jetpack compose", "ionic", "capacitor",
    },
    "testing": {
        "jest", "mocha", "cypress", "selenium", "pytest",
        "junit", "postman", "insomnia", "playwright", "vitest",
    },
}

# ═══════════════════════════════════════════════════════════════════════════
#  KEYWORD DATABASES  (generic — not hardcoded to specific schools/cities)
# ═══════════════════════════════════════════════════════════════════════════

TITLE_KEYWORDS: Set[str] = {
    "intern", "internship", "engineer", "developer", "analyst",
    "manager", "director", "consultant", "architect", "designer",
    "lead", "senior", "junior", "associate", "specialist",
    "coordinator", "administrator", "officer", "executive",
    "assistant", "trainee", "fellow", "scientist", "researcher",
    "head", "vp", "cto", "ceo", "coo", "cfo", "founder", "co-founder",
    "full-stack", "fullstack", "frontend", "front-end",
    "backend", "back-end", "devops", "qa", "tester",
    "instructor", "professor", "teacher", "lecturer", "tutor",
    "marketing", "sales", "product", "project", "program", "data",
    "software", "hardware", "network", "system", "cloud", "mobile", "web",
    "technician", "operator", "mechanic", "accountant", "auditor",
    "strategist", "planner", "supervisor", "foreman",
    "editor", "writer", "content", "copywriter", "journalist",
    "nurse", "doctor", "therapist", "pharmacist", "dietitian",
    "chef", "cook", "bartender", "receptionist", "clerk",
}

INSTITUTION_KEYWORDS: Set[str] = {
    # Generic terms (match any university/college worldwide)
    "university", "college", "institute", "school", "academy",
    "polytechnic", "conservatory", "seminary",
    "universität", "université", "universidad", "università",
    "univ", "inst", "tech",
    # India
    "iit", "nit", "iiit", "bits", "vit", "srm", "upes",
    "amity", "lovely professional", "manipal", "symbiosis",
    "thapar", "dtu", "nsut", "jiit", "lnmiit", "iisc",
    "anna university", "jadavpur", "banaras", "aligarh",
    "chandigarh university", "lpu", "kiit", "sastra",
    # US / UK / International
    "mit", "stanford", "harvard", "oxford", "cambridge",
    "berkeley", "caltech", "yale", "princeton", "columbia",
    "nyu", "georgia tech", "carnegie mellon", "cornell",
    "imperial", "ucl", "eth zurich", "epfl", "tsinghua",
    "peking", "nus", "nanyang", "kaist",
}

LOCATION_WORDS: Set[str] = {
    # India - Cities
    "dehradun", "uttarakhand", "delhi", "new delhi", "mumbai", "bangalore",
    "bengaluru", "hyderabad", "chennai", "pune", "kolkata", "noida",
    "gurgaon", "gurugram", "ahmedabad", "jaipur", "lucknow", "chandigarh",
    "indore", "bhopal", "patna", "nagpur", "coimbatore", "vizag",
    "kochi", "thiruvananthapuram", "mysore", "mangalore", "surat",
    "vadodara", "rajkot", "varanasi", "agra", "kanpur", "meerut",
    "guwahati", "bhubaneswar", "ranchi", "raipur", "jodhpur",
    "amritsar", "ludhiana", "faridabad", "ghaziabad", "greater noida",
    "mohali", "panchkula", "roorkee", "pilani", "vellore", "manipal",
    # India - States
    "kerala", "karnataka", "maharashtra", "tamil nadu", "telangana",
    "rajasthan", "gujarat", "uttar pradesh", "madhya pradesh", "haryana",
    "bihar", "chhattisgarh", "odisha", "west bengal", "assam",
    "jharkhand", "andhra pradesh", "punjab", "himachal pradesh",
    "jammu", "kashmir", "goa",
    # US - Cities
    "san francisco", "los angeles", "seattle", "chicago", "boston",
    "austin", "denver", "atlanta", "portland", "washington",
    "new york", "houston", "dallas", "phoenix", "san diego",
    "san jose", "philadelphia", "minneapolis", "raleigh", "charlotte",
    "nashville", "pittsburgh", "detroit", "miami", "tampa",
    "orlando", "salt lake city", "las vegas", "sacramento",
    # US - States
    "california", "new york", "texas", "florida", "illinois",
    "massachusetts", "washington", "georgia", "colorado", "virginia",
    "north carolina", "pennsylvania", "ohio", "michigan", "new jersey",
    "maryland", "oregon", "minnesota", "arizona", "tennessee",
    "indiana", "connecticut",
    # Other countries & cities
    "london", "manchester", "birmingham", "edinburgh", "dublin",
    "toronto", "vancouver", "montreal", "sydney", "melbourne",
    "berlin", "munich", "paris", "amsterdam", "singapore",
    "hong kong", "tokyo", "seoul", "beijing", "shanghai",
    "dubai", "abu dhabi", "doha", "riyadh",
    # Country-level
    "india", "usa", "uk", "canada", "australia", "germany",
    "france", "netherlands", "singapore", "japan", "china",
    "united states", "united kingdom",
    # Work modes
    "remote", "hybrid", "onsite", "on-site",
}

# ═══════════════════════════════════════════════════════════════════════════
#  GLUED HEADERS  (PDF exports with no newline after heading — see cleaner.fix_glued_section_headers)
#  Longest phrases first (tuple order preserved; cleaner sorts by len too).
# ═══════════════════════════════════════════════════════════════════════════

GLUED_SECTION_HEADER_PHRASES: Tuple[str, ...] = (
    "ACHIEVEMENTS & EXTRACURRICULARS",
    "ACHIEVEMENTS AND EXTRACURRICULARS",
    "ACHIEVEMENTS & EXTRACURRICULAR ACTIVITIES",
    "PROFESSIONAL SUMMARY",
    "EXECUTIVE SUMMARY",
    "CAREER OBJECTIVE",
    "CAREER SUMMARY",
    "TECHNICAL SKILLS",
    "CORE COMPETENCIES",
    "WORK EXPERIENCE",
    "PROFESSIONAL EXPERIENCE",
    "RELEVANT EXPERIENCE",
    "INTERNSHIP EXPERIENCE",
    "EMPLOYMENT HISTORY",
    "EDUCATIONAL BACKGROUND",
    "ACADEMIC BACKGROUND",
    "PROFESSIONAL BACKGROUND",
    "PROFESSIONAL DEVELOPMENT",
    "PERSONAL PROJECTS",
    "KEY PROJECTS",
    "SELECTED PROJECTS",
    "PROJECT EXPERIENCE",
    "INTERNSHIPS",
    "CERTIFICATIONS",
    "ACHIEVEMENTS",
    "EDUCATION",
    "EXPERIENCE",
    "PROJECTS",
    "LEADERSHIP",
    "PUBLICATIONS",
    "REFERENCES",
)

COMPOUND_JOB_TITLE_PHRASES: Tuple[str, ...] = (
    "site reliability engineer",
    "machine learning engineer",
    "software engineer intern",
    "associate software engineer",
    "senior software engineer",
    "junior software engineer",
    "full stack developer",
    "full-stack developer",
    "full stack",
    "backend developer",
    "frontend developer",
    "front-end developer",
    "back-end developer",
    "web developer intern",
    "web developer",
    "software engineer",
    "backend engineer",
    "frontend engineer",
    "devops engineer",
    "data scientist",
    "data engineer",
    "product manager",
    "project manager",
    "business analyst",
    "technical lead",
    "engineering manager",
    "platform engineer",
    "core technical member",
    "research intern",
    "graduate intern",
    "engineering intern",
    "developer intern",
    "student intern",
    "research assistant",
)

# ═══════════════════════════════════════════════════════════════════════════
#  SECTION HEADINGS  (comprehensive — handles diverse resume formats)
# ═══════════════════════════════════════════════════════════════════════════

SECTION_HEADINGS: Dict[str, re.Pattern] = {
    "summary": re.compile(
        r"^(?:professional\s+)?(?:summary|objective|profile|"
        r"about\s+me|career\s+(?:objective|summary|profile)|"
        r"personal\s+(?:statement|profile|summary)|"
        r"executive\s+summary|overview|introduction|"
        r"highlights?|key\s+(?:qualifications?|strengths?)|"
        r"core\s+(?:competenc(?:ies|e)|strengths?)|"
        r"areas?\s+of\s+expertise)",
        re.IGNORECASE,
    ),
    "experience": re.compile(
        r"^(?:(?:work|professional|relevant|related|industry)\s+)?"
        r"(?:experience|employment|history|career\s+history|"
        r"work\s+history|positions?\s+held)"
        r"|^internships?"
        r"|^(?:work|job|career|employment)\s+experience"
        r"|^professional\s+background"
        r"|^(?:relevant|related)\s+experience",
        re.IGNORECASE,
    ),
    "education": re.compile(
        r"^(?:education|academic|qualifications?|"
        r"educational\s+(?:background|details|qualifications?)|"
        r"academic\s+(?:background|qualifications?|credentials?)|"
        r"degrees?|schooling|studies)",
        re.IGNORECASE,
    ),
    "skills": re.compile(
        r"^(?:(?:technical|core|key|relevant|professional|additional)\s+)?"
        r"(?:skills|competenc(?:ies|e)|proficienc(?:ies|y)|expertise)"
        r"|^technologies"
        r"|^tech(?:nical)?\s+(?:stack|proficiency|expertise)"
        r"|^(?:tools?\s*(?:&|and)\s*technologies)"
        r"|^(?:programming|computer|software)\s+skills"
        r"|^(?:languages?\s*(?:&|and)\s*(?:frameworks?|tools?|technologies))",
        re.IGNORECASE,
    ),
    "projects": re.compile(
        r"^(?:(?:personal|academic|key|notable|selected|side|open\s*-?\s*source)\s+)?"
        r"(?:projects?|portfolio|builds?)"
        r"|^(?:project\s+(?:experience|work|highlights?))",
        re.IGNORECASE,
    ),
    "leadership": re.compile(
        r"^leadership(?:\s+(?:experience|roles?|activities|skills?))?|"
        r"^executive\s+leadership|"
        r"^community\s+leadership|"
        r"^organizational\s+leadership",
        re.IGNORECASE,
    ),
    "accomplishments": re.compile(
        r"^(?:accomplishments?|achievements?|awards?\s*(?:&|and)?\s*(?:honors?)?|"
        r"honors?\s*(?:&|and)?\s*awards?|"
        r"achievements?\s*(?:&|and)?\s*extracurricular(?:\s+activities)?|"
        r"certifications?\s*(?:&|and)?\s*(?:licenses?)?|"
        r"licenses?\s*(?:&|and)?\s*certifications?|"
        r"courses?\s*(?:&|and)?\s*certifications?|"
        r"training|recognition|distinctions?|"
        r"professional\s+development|"
        r"extra\s*-?\s*curricular(?:\s+activities)?|"
        r"activities|co\s*-?\s*curricular|"
        r"volunteering|volunteer(?:\s+(?:experience|work))?|"
        r"community\s+(?:service|involvement|engagement)|"
        r"publications?|papers?|"
        r"\bresearch\b(?:\s+(?:experience|publications?))?|"
        r"conferences?|talks?|presentations?|"
        r"memberships?|affiliations?|"
        r"interests?|hobbies|"
        r"languages?(?:\s+(?:known|spoken|proficiency))?|"
        r"references?)",
        re.IGNORECASE,
    ),
}

# ═══════════════════════════════════════════════════════════════════════════
#  BULLET DETECTION  (used by extractor)
# ═══════════════════════════════════════════════════════════════════════════

BULLET_CHARS = (
    r"\u2022\u00b7\u25aa\u25b8\u25ba\u25cb\u25a0\u25cf"
    r"\u25c6\u2023\u2043\u2219\u25b6\u25e6\u2666\u2756"
    r"\u29bf\ufffd"
)

BULLET_RE = re.compile(
    rf"^(?:[{BULLET_CHARS}\-\u2013\u2014*>]"
    r"|\d{1,2}[.)]\s"  # numbered lists: "1. ", "2) "
    r"|[a-z][.)]\s"     # lettered lists: "a) ", "b. "
    r")\s*"
)
