// 部署前在这里填入 Cloudflare Worker (cloud/worker.js) 的网址（结尾不要加 /）
// 若前端与 Worker 挂在同一个网域下（/api/*），留空字串 "" 即可。
// 本机测试也可用网址参数覆盖，例如 app.html?api=http://localhost:8787
window.NILAI_CONFIG = {
  API_BASE: "https://nilai-api.guanxi723-d47.workers.dev/",
};
