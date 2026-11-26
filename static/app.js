// ============================================================================
// Trợ lý mua sắm (frontend) - dùng chung cho mọi shop, shop lấy từ ?shop=<id>
// Đọc SSE thật từ /api/query (event: token | sources | done | error),
// quản lý sidebar lịch sử hội thoại (lưu ở database qua các API /api/conversations/*).
// ============================================================================

const SHOP_ID = (new URLSearchParams(location.search).get("shop") || "").trim().toLowerCase();
const STORAGE_PREFIX = "chatbot_" + (SHOP_ID || "default") + "_";
const SESSION_STORAGE_KEY = STORAGE_PREFIX + "session_id";
const TOKEN_STORAGE_KEY = STORAGE_PREFIX + "client_token";
let shopConfig = { name: "Shop", greeting: "" };

function storageGet(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }
function storageSet(k, v) { try { localStorage.setItem(k, v); } catch (e) {} }
function storageDel(k) { try { localStorage.removeItem(k); } catch (e) {} }

let clientToken = storageGet(TOKEN_STORAGE_KEY);

async function ensureClientToken(force) {
    if (clientToken && !force) return clientToken;
    const res = await fetch("/api/client/token", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ shop: SHOP_ID || null }),
    });
    if (!res.ok) throw new Error("Không lấy được phiên (" + res.status + ")");
    clientToken = (await res.json()).token;
    storageSet(TOKEN_STORAGE_KEY, clientToken);
    return clientToken;
}

// Mọi lời gọi API đều kèm shop + token ký bởi server. Token hỏng/hết hạn
// (vd server đổi SECRET_KEY) -> xin token mới và thử lại 1 lần.
async function apiFetch(url, options = {}, retried = false) {
    await ensureClientToken();
    const headers = Object.assign({}, options.headers || {}, { "X-Client-Token": clientToken });
    if (SHOP_ID) headers["X-Shop"] = SHOP_ID;
    const res = await fetch(url, Object.assign({}, options, { headers }));
    if (res.status === 401 && !retried) {
        await ensureClientToken(true);
        return apiFetch(url, options, true);
    }
    return res;
}

async function errorDetail(res) {
    try { const j = await res.json(); if (j && j.detail) return j.detail; } catch (e) {}
    return "Lỗi kết nối tới server (" + res.status + ")";
}

async function loadShopConfig() {
    try {
        const res = await fetch("/api/shop/config" + (SHOP_ID ? "?shop=" + encodeURIComponent(SHOP_ID) : ""));
        if (res.ok) shopConfig = await res.json();
    } catch (e) {}
    document.title = (shopConfig.name || "Shop") + " - Trợ lý mua sắm";
    document.querySelectorAll("[data-shop-name]").forEach((el) => { el.textContent = shopConfig.name || "Shop"; });
}

const elMessages = document.getElementById("messages");
const elScroll = document.getElementById("chat-scroll");
const elForm = document.getElementById("composer-form");
const elInput = document.getElementById("query-input");
const elSendBtn = document.getElementById("btn-send");
const elNewChatBtn = document.getElementById("btn-new-chat");
const elSidebar = document.getElementById("sidebar");
const elSidebarOverlay = document.getElementById("sidebar-overlay");
const elSidebarToggle = document.getElementById("btn-sidebar-toggle");
const elConversationList = document.getElementById("conversation-list");

let sessionId = storageGet(SESSION_STORAGE_KEY) || null;
let isStreaming = false;
let conversations = []; // cache danh sách hội thoại hiển thị ở sidebar

// ---------------------------------------------------------------------------
// Tiện ích hiển thị chung
// ---------------------------------------------------------------------------

function escapeHtml(str) {
    return str
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

// Bien URL tran trong text (neu co, vd nhanh RAG semantic LLM tu chen link) thanh
// the <a> click duoc - thay vi chi la chu de doc/copy tay.
function autolinkUrls(escapedHtml) {
    return escapedHtml.replace(/(https?:\/\/[^\s<]+)/g, (url) => {
        const cleaned = url.replace(/[.,;:)]+$/, "");
        const trailing = url.slice(cleaned.length);
        return `<a href="${cleaned}" target="_blank" rel="noopener noreferrer">${cleaned}</a>${trailing}`;
    });
}

// Chuyển markdown rút gọn (theo đúng quy tắc SYSTEM_PROMPT của backend:
// **in đậm** cho tiêu đề, "- " cho danh sách, không dùng #) sang HTML an toàn.
function formatAssistantText(raw) {
    const escaped = autolinkUrls(escapeHtml(raw));
    const lines = escaped.split("\n");
    let html = "";
    let inList = false;

    const closeList = () => {
        if (inList) {
            html += "</ul>";
            inList = false;
        }
    };

    for (const rawLine of lines) {
        const line = rawLine.trim();
        if (line.startsWith("- ")) {
            if (!inList) {
                html += "<ul>";
                inList = true;
            }
            html += `<li>${line.slice(2)}</li>`;
        } else if (line === "") {
            closeList();
        } else {
            closeList();
            html += `<p>${line}</p>`;
        }
    }
    closeList();

    html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    return html;
}

// Định dạng số tiền dạng chuỗi backend gửi (vd "189.000") thành "189.000đ"
function formatPriceLabel(price) {
    if (!price) return "";
    const str = String(price).trim();
    return str.endsWith("đ") ? str : `${str}đ`;
}

// Chấp nhận cả 2 dạng: dict {label,url,price,discount} (chuẩn mới) hoặc string
// trần (phòng trường hợp dữ liệu cũ/không đầy đủ), luôn trả về cấu trúc thống nhất.
function normalizeSourceItem(raw) {
    if (raw && typeof raw === "object") {
        return {
            label: raw.label || "Sản phẩm",
            url: raw.url || null,
            price: raw.price || null,
            discount: raw.discount || null,
        };
    }
    const str = String(raw || "");
    const withParen = str.match(/^(.*)\((https?:\/\/[^\s)]+)\)\s*$/);
    if (withParen) {
        return { label: withParen[1].trim() || "Sản phẩm", url: withParen[2], price: null, discount: null };
    }
    if (/^https?:\/\//.test(str.trim())) {
        return { label: "Sản phẩm", url: str.trim(), price: null, discount: null };
    }
    return { label: str, url: null, price: null, discount: null };
}

function renderSourceCards(container, sources) {
    if (!sources || !sources.length) return;
    const wrap = document.createElement("div");
    wrap.className = "source-cards";
    let hasAny = false;

    sources.forEach((raw) => {
        const { label, url, price, discount } = normalizeSourceItem(raw);
        // Bo qua hoan toan nguon KHONG co url that (vd muc chinh sach tham khao)
        // - nguoi dung khong quan tam nguon tham khao khong bam duoc, chi hien
        // card cho nhung gi thuc su la link (san pham).
        if (!url) return;
        hasAny = true;

        const card = document.createElement("a");
        card.className = "source-card";
        card.href = url;
        card.target = "_blank";
        card.rel = "noopener noreferrer";

        const title = document.createElement("div");
        title.className = "source-card-title";
        title.textContent = label;
        card.appendChild(title);

        if (price || discount) {
            const meta = document.createElement("div");
            meta.className = "source-card-meta";
            if (price) {
                const priceEl = document.createElement("span");
                priceEl.className = "source-card-price";
                priceEl.textContent = formatPriceLabel(price);
                meta.appendChild(priceEl);
            }
            if (discount) {
                const badge = document.createElement("span");
                badge.className = "source-card-discount";
                badge.textContent = `-${discount}%`;
                meta.appendChild(badge);
            }
            card.appendChild(meta);
        }

        const link = document.createElement("span");
        link.className = "source-card-link";
        link.textContent = "Xem chi tiết →";
        card.appendChild(link);

        wrap.appendChild(card);
    });

    if (hasAny) {
        container.appendChild(wrap);
    }
}

function scrollToBottom() {
    elScroll.scrollTop = elScroll.scrollHeight;
}

function clearEmptyState() {
    const empty = elMessages.querySelector(".empty-state-row");
    if (empty) empty.remove();
}

function showEmptyState() {
    elMessages.innerHTML = "";
    const row = document.createElement("div");
    row.className = "empty-state-row";
    row.innerHTML = `
        <div class="empty-state">
            <h2>Xin chào! 🌿</h2>
            <p>${escapeHtml(shopConfig.greeting || ("Mình là trợ lý mua sắm của " + (shopConfig.name || "shop") + ". Hỏi mình về sản phẩm, giá cả, khuyến mãi, hoặc chính sách đổi trả - vận chuyển nhé."))}</p>
            <div class="suggestions">
                <button type="button" class="suggestion-chip" data-q="Sản phẩm nào đang giảm giá nhiều nhất?">Giảm giá nhiều nhất?</button>
                <button type="button" class="suggestion-chip" data-q="Chính sách đổi trả hàng như thế nào?">Chính sách đổi trả?</button>
                <button type="button" class="suggestion-chip" data-q="Có sản phẩm nào dưới 100k không?">Sản phẩm dưới 100k?</button>
            </div>
        </div>
    `;
    elMessages.appendChild(row);
    row.querySelectorAll(".suggestion-chip").forEach((btn) => {
        btn.addEventListener("click", () => {
            elInput.value = btn.dataset.q;
            elForm.requestSubmit();
        });
    });
}

// ---------------------------------------------------------------------------
// Dựng bong bóng tin nhắn
// ---------------------------------------------------------------------------

function addUserBubble(text) {
    clearEmptyState();
    const row = document.createElement("div");
    row.className = "msg-row user";
    const bubble = document.createElement("div");
    bubble.className = "bubble user";
    bubble.textContent = text;
    row.appendChild(bubble);
    elMessages.appendChild(row);
}

function addTypingIndicator() {
    const row = document.createElement("div");
    row.className = "msg-row assistant typing-row";
    row.id = "typing-indicator";
    row.innerHTML = `<div class="typing-dots"><span></span><span></span><span></span></div>`;
    elMessages.appendChild(row);
    scrollToBottom();
    return row;
}

function removeTypingIndicator() {
    const el = document.getElementById("typing-indicator");
    if (el) el.remove();
}

function createAssistantBubble() {
    const row = document.createElement("div");
    row.className = "msg-row assistant";
    const bubble = document.createElement("div");
    bubble.className = "bubble assistant";
    const content = document.createElement("div");
    content.className = "bubble-content";
    bubble.appendChild(content);
    row.appendChild(bubble);
    elMessages.appendChild(row);
    return { row, bubble, content };
}

function showErrorBubble(message) {
    clearEmptyState();
    const row = document.createElement("div");
    row.className = "msg-row assistant";
    row.innerHTML = `<div class="bubble error">${escapeHtml(message)}</div>`;
    elMessages.appendChild(row);
    scrollToBottom();
}

// Render lai TOAN BO lich su 1 hoi thoai da luu (khong stream, hien thi tinh)
// - dung khi nguoi dung mo lai 1 hoi thoai cu tu sidebar.
function renderHistoryMessages(messages) {
    elMessages.innerHTML = "";
    if (!messages || !messages.length) {
        showEmptyState();
        return;
    }
    messages.forEach((m) => {
        if (m.role === "user") {
            addUserBubble(m.content);
        } else {
            const { content } = createAssistantBubble();
            content.innerHTML = formatAssistantText(m.content);
            if (m.sources && m.sources.length) {
                renderSourceCards(content, m.sources);
            }
        }
    });
    scrollToBottom();
}

// ---------------------------------------------------------------------------
// Gọi API + đọc SSE thật (event: token | sources | done | error)
// ---------------------------------------------------------------------------

async function sendQuery(question) {
    if (isStreaming) return;
    isStreaming = true;
    elSendBtn.disabled = true;

    addUserBubble(question);
    addTypingIndicator();
    scrollToBottom();

    let accumulatedText = "";
    let assistantEls = null;
    let receivedFirstToken = false;

    try {
        const res = await apiFetch("/api/query", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query: question, session_id: sessionId }),
        });

        const headerSessionId = res.headers.get("X-Session-Id");
        if (headerSessionId) {
            sessionId = headerSessionId;
            storageSet(SESSION_STORAGE_KEY, sessionId);
        }

        if (!res.ok || !res.body) {
            throw new Error(await errorDetail(res));
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });

            let boundary;
            while ((boundary = buffer.indexOf("\n\n")) !== -1) {
                const rawEvent = buffer.slice(0, boundary);
                buffer = buffer.slice(boundary + 2);
                if (!rawEvent.trim()) continue;

                const { eventType, payload } = parseSSERecord(rawEvent);

                if (eventType === "token") {
                    if (!receivedFirstToken) {
                        receivedFirstToken = true;
                        removeTypingIndicator();
                        assistantEls = createAssistantBubble();
                    }
                    accumulatedText += payload.token || "";
                    assistantEls.content.innerHTML =
                        formatAssistantText(accumulatedText) + '<span class="caret"></span>';
                    scrollToBottom();
                } else if (eventType === "sources") {
                    if (!assistantEls) {
                        removeTypingIndicator();
                        assistantEls = createAssistantBubble();
                    }
                    renderSourceCards(assistantEls.content, payload.sources);
                    scrollToBottom();
                } else if (eventType === "error") {
                    removeTypingIndicator();
                    showErrorBubble(payload.message || "Đã có lỗi xảy ra, bạn thử lại nhé.");
                } else if (eventType === "done") {
                    if (assistantEls) {
                        const caret = assistantEls.content.querySelector(".caret");
                        if (caret) caret.remove();
                    }
                }
            }
        }
    } catch (err) {
        removeTypingIndicator();
        showErrorBubble(err.message);
    } finally {
        isStreaming = false;
        elSendBtn.disabled = false;
        removeTypingIndicator();
        // Sau khi hoan tat 1 luot hoi-dap, dong bo lai sidebar: hoi thoai vua
        // tra loi se len dau danh sach (hoac xuat hien lan dau neu la moi).
        refreshConversationList();
    }
}

function parseSSERecord(raw) {
    // Backend: dòng không có "event:" mặc định là loại "token".
    let eventType = "token";
    const dataLines = [];
    for (const line of raw.split("\n")) {
        if (line.startsWith("event:")) {
            eventType = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trim());
        }
    }
    let payload = {};
    try {
        payload = dataLines.length ? JSON.parse(dataLines.join("\n")) : {};
    } catch (e) {
        payload = {};
    }
    return { eventType, payload };
}

// ---------------------------------------------------------------------------
// Sidebar: danh sách lịch sử hội thoại
// ---------------------------------------------------------------------------

function formatRelativeTime(unixSeconds) {
    const now = Date.now() / 1000;
    const diff = now - unixSeconds;
    if (diff < 60) return "Vừa xong";
    if (diff < 3600) return Math.floor(diff / 60) + " phút trước";
    if (diff < 86400) return Math.floor(diff / 3600) + " giờ trước";
    if (diff < 172800) return "Hôm qua";
    const d = new Date(unixSeconds * 1000);
    return d.toLocaleDateString("vi-VN");
}

async function fetchConversations() {
    try {
        const res = await apiFetch("/api/conversations");
        if (!res.ok) return [];
        return await res.json();
    } catch (e) {
        return [];
    }
}

function renderConversationList() {
    elConversationList.innerHTML = "";

    if (!conversations.length) {
        const empty = document.createElement("div");
        empty.className = "conversation-empty";
        empty.textContent = "Chưa có cuộc trò chuyện nào. Bắt đầu hỏi mình gì đó nhé!";
        elConversationList.appendChild(empty);
        return;
    }

    conversations.forEach((conv) => {
        const item = document.createElement("div");
        item.className = "conversation-item" + (conv.session_id === sessionId ? " active" : "");

        const text = document.createElement("div");
        text.className = "conversation-item-text";
        const title = document.createElement("div");
        title.className = "conversation-item-title";
        title.textContent = conv.title;
        const time = document.createElement("div");
        time.className = "conversation-item-time";
        time.textContent = formatRelativeTime(conv.updated_at);
        text.appendChild(title);
        text.appendChild(time);

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "conversation-item-delete";
        delBtn.title = "Xóa cuộc trò chuyện";
        delBtn.innerHTML = `<svg viewBox="0 0 20 20" width="15" height="15" fill="none"><path d="M4 6H16M8 6V4.5C8 4 8.4 3.5 9 3.5H11C11.6 3.5 12 4 12 4.5V6M14.5 6L14 15.5C14 16 13.5 16.5 13 16.5H7C6.5 16.5 6 16 6 15.5L5.5 6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
        delBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            handleDeleteConversation(conv.session_id);
        });

        item.appendChild(text);
        item.appendChild(delBtn);
        item.addEventListener("click", () => loadConversation(conv.session_id));

        elConversationList.appendChild(item);
    });
}

async function refreshConversationList() {
    conversations = await fetchConversations();
    renderConversationList();
}

async function loadConversation(targetSessionId) {
    if (isStreaming || targetSessionId === sessionId) return;
    sessionId = targetSessionId;
    storageSet(SESSION_STORAGE_KEY, sessionId);
    renderConversationList();
    closeSidebarOnMobile();

    try {
        const res = await apiFetch(`/api/conversations/${encodeURIComponent(sessionId)}/messages`);
        const messages = res.ok ? await res.json() : [];
        renderHistoryMessages(messages);
    } catch (e) {
        showErrorBubble("Không tải được lịch sử cuộc trò chuyện này.");
    }
    elInput.focus();
}

async function handleDeleteConversation(targetSessionId) {
    if (!confirm("Xóa cuộc trò chuyện này? Không thể hoàn tác.")) return;
    try {
        await apiFetch(`/api/conversations/${encodeURIComponent(targetSessionId)}`, { method: "DELETE" });
    } catch (e) {
        // bo qua loi mang - van cap nhat UI o phia client
    }
    conversations = conversations.filter((c) => c.session_id !== targetSessionId);
    renderConversationList();

    if (targetSessionId === sessionId) {
        await startNewConversation();
    }
}

async function startNewConversation() {
    try {
        const res = await apiFetch("/api/session/new", { method: "POST" });
        const data = await res.json();
        sessionId = data.session_id;
    } catch (e) {
        sessionId = null;
        storageDel(SESSION_STORAGE_KEY);
    }
    if (sessionId) {
        storageSet(SESSION_STORAGE_KEY, sessionId);
    }
    showEmptyState();
    renderConversationList();
}

// ---------------------------------------------------------------------------
// Toggle sidebar (desktop: thu gọn/mở rộng - mobile: drawer + overlay)
// ---------------------------------------------------------------------------

function isMobileViewport() {
    return window.innerWidth <= 860;
}

function setSidebarOpen(open) {
    elSidebar.classList.toggle("sidebar-hidden", !open);
    if (isMobileViewport()) {
        elSidebarOverlay.classList.toggle("visible", open);
    } else {
        elSidebarOverlay.classList.remove("visible");
    }
}

function closeSidebarOnMobile() {
    if (isMobileViewport()) setSidebarOpen(false);
}

elSidebarToggle.addEventListener("click", () => {
    setSidebarOpen(elSidebar.classList.contains("sidebar-hidden"));
});
elSidebarOverlay.addEventListener("click", () => setSidebarOpen(false));

// ---------------------------------------------------------------------------
// Sự kiện giao diện
// ---------------------------------------------------------------------------

function autoGrowTextarea() {
    elInput.style.height = "auto";
    elInput.style.height = Math.min(elInput.scrollHeight, 140) + "px";
}

elInput.addEventListener("input", autoGrowTextarea);

elInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        elForm.requestSubmit();
    }
});

elForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const question = elInput.value.trim();
    if (!question || isStreaming) return;
    elInput.value = "";
    autoGrowTextarea();
    sendQuery(question);
});

elNewChatBtn.addEventListener("click", async () => {
    if (isStreaming) return;
    await startNewConversation();
    closeSidebarOnMobile();
    elInput.focus();
});

// ---------------------------------------------------------------------------
// Khởi động
// ---------------------------------------------------------------------------

async function init() {
    await loadShopConfig();
    setSidebarOpen(!isMobileViewport());

    conversations = await fetchConversations();
    renderConversationList();

    if (sessionId && conversations.some((c) => c.session_id === sessionId)) {
        // Khoi phuc dung hoi thoai da mo lan truoc (neu con ton tai)
        try {
            const res = await apiFetch(`/api/conversations/${encodeURIComponent(sessionId)}/messages`);
            const messages = res.ok ? await res.json() : [];
            renderHistoryMessages(messages);
        } catch (e) {
            showEmptyState();
        }
    } else {
        showEmptyState();
    }

    elInput.focus();
}

init();