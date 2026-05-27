<template>
  <nav class="navbar">
    <div class="container nav-inner">
      <NuxtLink to="/" class="nav-brand">
        <AppIcon name="hexagon" :size="22" class="nav-icon" />
        <span class="nav-title">FedFraud<span class="nav-title-accent">Demo</span></span>
      </NuxtLink>

      <div class="nav-links">
        <NuxtLink to="/" class="nav-link" active-class="nav-link-active" exact>Home</NuxtLink>
        <NuxtLink to="/simulate" class="nav-link" active-class="nav-link-active">Simulate</NuxtLink>
        <NuxtLink to="/algorithm" class="nav-link" active-class="nav-link-active">Algorithm</NuxtLink>
        <NuxtLink to="/results" class="nav-link" active-class="nav-link-active">Results</NuxtLink>
      </div>

      <span class="badge badge-gold">Thesis 2026</span>
    </div>
  </nav>
</template>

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
.nav-icon {
  font-size: 1.4rem;
  color: var(--bank1-light);
  line-height: 1;
}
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

@media (max-width: 600px) {
  .nav-links { display: none; }
}
</style>
