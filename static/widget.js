/*
 * Widget nhúng chatbot. Shop dán 1 dòng vào website:
 *   <script src="https://<may-chu>/widget.js" data-shop="<shop-id>" async></script>
 * Tuỳ chọn: data-color="#234F3A" data-position="left" data-label="Tư vấn"
 * Chatbot chạy trong iframe cùng domain với máy chủ - chỉ hiện được trên các
 * domain shop đã khai báo trong trang quản trị (CSP frame-ancestors).
 */
(function () {
    var script = document.currentScript || document.querySelector('script[data-shop][src*="widget.js"]');
    if (!script || window.__shopChatbotLoaded) return;
    window.__shopChatbotLoaded = true;

    var shop = script.getAttribute("data-shop") || "";
    var color = script.getAttribute("data-color") || "#234F3A";
    var left = script.getAttribute("data-position") === "left";
    var label = script.getAttribute("data-label") || "Tư vấn";
    var base = new URL(script.src).origin;

    var side = left ? "left:20px;" : "right:20px;";
    var btn = document.createElement("button");
    btn.type = "button";
    btn.setAttribute("aria-label", "Mở chat tư vấn");
    btn.style.cssText = "position:fixed;bottom:20px;" + side + "z-index:2147483646;border:0;border-radius:999px;" +
        "padding:12px 18px;background:" + color + ";color:#fff;font:600 15px/1.2 system-ui,sans-serif;" +
        "box-shadow:0 6px 20px rgba(0,0,0,.2);cursor:pointer";
    btn.textContent = "💬 " + label;

    var frame = null;
    var open = false;

    function makeFrame() {
        frame = document.createElement("iframe");
        frame.src = base + "/chat?shop=" + encodeURIComponent(shop) + "&embed=1";
        frame.title = "Chat tư vấn";
        frame.allow = "clipboard-write";
        var mobile = window.matchMedia("(max-width: 600px)").matches;
        frame.style.cssText = "position:fixed;z-index:2147483647;border:0;background:#fff;" +
            "box-shadow:0 10px 40px rgba(0,0,0,.25);" +
            (mobile ? "inset:0;width:100%;height:100%;"
                    : "bottom:80px;" + side + "width:400px;height:620px;max-height:calc(100vh - 100px);border-radius:16px;");
        document.body.appendChild(frame);
    }

    btn.addEventListener("click", function () {
        if (!frame) makeFrame();
        open = !open;
        frame.style.display = open ? "block" : "none";
        btn.textContent = open ? "✕ Đóng" : "💬 " + label;
        var mobile = window.matchMedia("(max-width: 600px)").matches;
        if (mobile) btn.style.zIndex = open ? "2147483647" : "2147483646";
    });

    if (document.body) document.body.appendChild(btn);
    else document.addEventListener("DOMContentLoaded", function () { document.body.appendChild(btn); });
})();
