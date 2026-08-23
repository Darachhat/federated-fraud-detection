<script setup lang="ts">
const route = useRoute()

const navItems = [
  { label: 'Dashboard', to: '/', icon: 'dashboard' },
]
</script>

<template>
  <div class="flex h-dvh overflow-hidden bg-slate-100 text-slate-800">
    <aside class="hidden h-dvh w-36 shrink-0 flex-col bg-[#1a233a] md:flex">
      <div class="flex h-20 items-center justify-center border-b border-slate-700">
        <div class="flex h-11 w-11 items-center justify-center rounded-lg bg-amber-400 text-sm font-semibold text-slate-950">
          TF
        </div>
      </div>

      <nav class="flex flex-1 flex-col gap-2 overflow-y-auto p-2 pt-4">
        <NuxtLink
          v-for="item in navItems"
          :key="item.to"
          :to="item.to"
          class="flex flex-col items-center justify-center gap-1.5 rounded-xl p-3 text-sm text-slate-400 transition hover:bg-slate-700/30 hover:text-white"
          :class="route.path === item.to ? 'border-b-2 border-amber-400 bg-slate-700/50 text-amber-400' : ''"
        >
          <span class="material-icons-outlined text-[24px]">{{ item.icon }}</span>
          <span>{{ item.label }}</span>
        </NuxtLink>
      </nav>

      <div class="p-3 text-center text-xs font-mono text-slate-500">
        v1.0.0
      </div>
    </aside>

    <div class="flex h-dvh min-w-0 flex-1 flex-col overflow-y-auto">
      <header class="sticky top-0 z-30 flex h-16 shrink-0 items-center justify-between border-b border-slate-200 bg-white px-4 shadow-sm md:px-6">
        <div class="flex items-center gap-3">
          <div class="flex h-9 w-9 items-center justify-center rounded-lg bg-[#1a233a] text-xs font-semibold text-amber-300 md:hidden">
            TF
          </div>
          <div>
            <p class="text-xs uppercase text-slate-400">Template</p>
            <h1 class="text-lg font-medium leading-tight text-slate-900">Default Pattern</h1>
          </div>
        </div>

        <div id="header-actions" class="flex items-center gap-3 empty:hidden" />
      </header>

      <main class="flex-1 p-4 pb-20 md:p-6">
        <slot />
      </main>
    </div>

    <nav class="fixed inset-x-0 bottom-0 z-40 flex border-t border-slate-700 bg-[#1a233a] shadow-2xl md:hidden">
      <NuxtLink
        v-for="item in navItems"
        :key="item.to"
        :to="item.to"
        class="flex flex-1 flex-col items-center justify-center gap-0.5 px-3 py-2 text-xs transition"
        :class="route.path === item.to ? 'text-amber-400' : 'text-slate-500'"
      >
        <span class="material-icons-outlined text-[22px]">{{ item.icon }}</span>
        <span>{{ item.label }}</span>
      </NuxtLink>
    </nav>
  </div>
</template>
