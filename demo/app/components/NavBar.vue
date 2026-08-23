<template>
  <nav class="navbar">
    <div class="container nav-inner">
      <NuxtLink to="/" class="nav-brand">
        <AppIcon name="hexagon" :size="22" class="nav-icon" />
        <span class="nav-title">FedFraud<span class="nav-title-accent">Demo</span></span>
      </NuxtLink>

      <!-- Desktop links -->
      <div class="nav-links">
        <NuxtLink to="/"          class="nav-link" active-class="nav-link-active" exact>Home</NuxtLink>
        <NuxtLink to="/simulate"  class="nav-link" active-class="nav-link-active">Simulate</NuxtLink>
        <NuxtLink to="/algorithm" class="nav-link" active-class="nav-link-active">Algorithm</NuxtLink>
        <NuxtLink to="/results"   class="nav-link" active-class="nav-link-active">Results</NuxtLink>
      </div>

      <div class="nav-right">
        <span class="badge badge-gold">Thesis 2026</span>

        <!-- Hamburger (mobile) -->
        <button
          class="hamburger"
          :class="{ open: menuOpen }"
          @click="menuOpen = !menuOpen"
          aria-label="Toggle menu"
        >
          <span /><span /><span />
        </button>
      </div>
    </div>

    <!-- Mobile drawer -->
    <Transition name="drawer">
      <div v-if="menuOpen" class="mobile-menu" @click="menuOpen = false">
        <NuxtLink to="/"          class="mob-link" active-class="mob-link-active" exact>Home</NuxtLink>
        <NuxtLink to="/simulate"  class="mob-link" active-class="mob-link-active">Simulate</NuxtLink>
        <NuxtLink to="/algorithm" class="mob-link" active-class="mob-link-active">Algorithm</NuxtLink>
        <NuxtLink to="/results"   class="mob-link" active-class="mob-link-active">Results</NuxtLink>
      </div>
    </Transition>
  </nav>
</template>

<script setup>
const menuOpen = ref(false)

// Close drawer on route change
const route = useRoute()
watch(() => route.path, () => { menuOpen.value = false })
</script>

<style scoped>
.navbar {
  position: fixed;
  top: 0; left: 0; right: 0;
  z-index: 100;
  height: var(--nav-h);
  background: rgba(10, 13, 20, 0.85);
  backdrop-filter: blur(20px);
  border-bottom: 1px solid var(--border);
}
.nav-inner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  height: 100%;
}
.nav-brand {
  display: flex;
  align-items: center;
  gap: 8px;
  font-weight: 700;
  font-size: 1.05rem;
}
.nav-icon { color: var(--bank1-light); }
.nav-title { color: var(--text); }
.nav-title-accent { color: var(--bank1-light); }

.nav-links {
  display: flex;
  gap: 4px;
}
.nav-link {
  padding: 6px 14px;
  border-radius: var(--radius-sm);
  font-size: 0.88rem;
  font-weight: 500;
  color: var(--text-muted);
  transition: all var(--trans);
}
.nav-link:hover,
.nav-link-active {
  color: var(--text);
  background: var(--surface2);
}

/* Right side */
.nav-right { display: flex; align-items: center; gap: 10px; }

/* Hamburger */
.hamburger {
  display: none;
  flex-direction: column;
  justify-content: center;
  gap: 5px;
  width: 32px;
  height: 32px;
  background: none;
  border: none;
  cursor: pointer;
  padding: 4px;
}
.hamburger span {
  display: block;
  height: 2px;
  background: var(--text-muted);
  border-radius: 2px;
  transition: all 0.3s ease;
  transform-origin: center;
}
.hamburger.open span:nth-child(1) { transform: translateY(7px) rotate(45deg); }
.hamburger.open span:nth-child(2) { opacity: 0; transform: scaleX(0); }
.hamburger.open span:nth-child(3) { transform: translateY(-7px) rotate(-45deg); }

/* Mobile drawer */
.mobile-menu {
  position: absolute;
  top: var(--nav-h);
  left: 0; right: 0;
  background: rgba(10, 13, 20, 0.97);
  backdrop-filter: blur(20px);
  border-bottom: 1px solid var(--border);
  padding: 12px 16px 20px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.mob-link {
  padding: 10px 16px;
  border-radius: var(--radius-sm);
  font-size: 0.95rem;
  font-weight: 500;
  color: var(--text-muted);
  transition: all var(--trans);
}
.mob-link:hover,
.mob-link-active {
  color: var(--text);
  background: var(--surface2);
}

/* Drawer animation */
.drawer-enter-active { transition: opacity 0.2s ease, transform 0.2s ease; }
.drawer-enter-from   { opacity: 0; transform: translateY(-8px); }
.drawer-leave-active { transition: opacity 0.15s ease; }
.drawer-leave-to     { opacity: 0; }

/* Responsive */
@media (max-width: 680px) {
  .nav-links { display: none; }
  .hamburger { display: flex; }
}
</style>
