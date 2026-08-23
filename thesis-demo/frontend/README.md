# templete_front

Nuxt frontend template for generic layout and component patterns.

## Stack

- Nuxt 4
- Vue 3
- Tailwind CSS

## Setup

```sh
npm install
cp .env.example .env
npm run dev
```

The dev server runs on Nuxt's default port unless you pass a different one:

```sh
npm run dev -- --port 3001
```

## Environment

Set these values in `.env` for local development:

```sh
NUXT_PUBLIC_APP_NAME=Template Front
```

## Notes

Generated and local-only folders are intentionally not included:

- `.git`
- `.nuxt`
- `.output`
- `node_modules`
- `.env`
