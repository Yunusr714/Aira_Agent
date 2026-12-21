package com.aira.agent

import android.graphics.Rect
import android.view.accessibility.AccessibilityNodeInfo
import org.json.JSONArray
import org.json.JSONObject

data class CapturedUiTree(
    val currentPackage: String,
    val nodesJson: JSONArray,
    val nodeMap: Map<Int, AccessibilityNodeInfo>,
    val compactText: String = "",
    val compactInteractiveText: String = "",
)

/**
 * Walks Android's AccessibilityNodeInfo hierarchy and serializes a compact,
 * semantic, token-efficient UI Tree (no screenshots required).
 */
object UiTreeExtractor {

    private const val MAX_NODES = 160
    private const val MAX_COMPACT_LINES = 55

    fun capture(root: AccessibilityNodeInfo?): CapturedUiTree {
        val nodesArray = JSONArray()
        val nodeMap = HashMap<Int, AccessibilityNodeInfo>()
        if (root == null) {
            return CapturedUiTree("", nodesArray, nodeMap, "")
        }

        val currentPkg = root.packageName?.toString().orEmpty()
        var nextId = 0
        val compactLines = ArrayList<String>(MAX_COMPACT_LINES)
        val interactiveLines = ArrayList<String>(24)

        fun collectChildLabel(parent: AccessibilityNodeInfo, depth: Int = 0): String {
            if (depth > 4) return ""
            val sb = StringBuilder()
            val limit = minOf(parent.childCount, 8)
            for (i in 0 until limit) {
                val c = parent.getChild(i) ?: continue
                if (!c.isVisibleToUser) continue
                val t = c.text?.toString()?.trim().orEmpty().ifBlank {
                    c.contentDescription?.toString()?.trim().orEmpty()
                }
                if (t.isNotEmpty()) {
                    if (sb.isNotEmpty()) sb.append(' ')
                    sb.append(t)
                } else {
                    val nested = collectChildLabel(c, depth + 1)
                    if (nested.isNotEmpty()) {
                        if (sb.isNotEmpty()) sb.append(' ')
                        sb.append(nested)
                    }
                }
                if (sb.length >= 60) break
            }
            return sb.toString().take(60)
        }

        fun shortenClass(clsName: String): String = when (clsName) {
            "Button" -> "Btn"
            "ImageButton" -> "ImgBtn"
            "TextView" -> "Txt"
            "EditText" -> "Input"
            "ImageView" -> "Img"
            "CheckBox" -> "Chk"
            "Switch" -> "Sw"
            else -> clsName.take(10)
        }

        fun traverse(node: AccessibilityNodeInfo?) {
            if (node == null || nextId >= MAX_NODES) return
            if (!node.isVisibleToUser) return

            var text = node.text?.toString()?.trim().orEmpty()
            val desc = node.contentDescription?.toString()?.trim().orEmpty()
            val resIdFull = node.viewIdResourceName?.trim().orEmpty()
            val shortResId = resIdFull.substringAfter(":id/", resIdFull)
            val isInteractive =
                node.isClickable || node.isEditable || node.isScrollable || node.isFocused
            if (isInteractive && text.isEmpty() && desc.isEmpty()) {
                text = collectChildLabel(node)
            }
            val hasMeaning = text.isNotEmpty() || desc.isNotEmpty() || shortResId.isNotEmpty()

            if (isInteractive || hasMeaning) {
                val id = nextId++
                nodeMap[id] = node

                val rect = Rect()
                node.getBoundsInScreen(rect)
                val shortCls = node.className?.toString()?.substringAfterLast('.') ?: "View"

                val obj = JSONObject().apply {
                    put("id", id)
                    put("cls", shortCls)
                    put("text", text)
                    put("desc", desc)
                    put("res_id", shortResId)
                    put("pkg", node.packageName?.toString().orEmpty())
                    put("clickable", node.isClickable)
                    put("editable", node.isEditable)
                    put("scrollable", node.isScrollable)
                    put("focused", node.isFocused)
                    if (node.isCheckable) {
                        put("checked", node.isChecked)
                    }
                    put(
                        "bounds",
                        JSONObject().apply {
                            put("left", rect.left)
                            put("top", rect.top)
                            put("right", rect.right)
                            put("bottom", rect.bottom)
                        },
                    )
                }
                nodesArray.put(obj)

                if (compactLines.size < MAX_COMPACT_LINES && (isInteractive || text.isNotEmpty() || desc.isNotEmpty())) {
                    val label = (text.ifEmpty { desc }).replace('"', '\'').take(44)
                    val flags = buildList {
                        if (node.isClickable) add("tap")
                        if (node.isEditable) add("edit")
                        if (node.isScrollable) add("scroll")
                    }.joinToString(",")
                    val line = buildString {
                        append('[').append(id).append("] ").append(shortenClass(shortCls))
                        if (label.isNotEmpty()) append(" \"").append(label).append('"')
                        else if (shortResId.isNotEmpty()) append(" #").append(shortResId.take(20))
                        if (flags.isNotEmpty()) append(" (").append(flags).append(')')
                    }
                    compactLines.add(line)
                    if (isInteractive && interactiveLines.size < 30) {
                        interactiveLines.add(line)
                    }
                }
            }

            for (i in 0 until node.childCount) {
                if (nextId >= MAX_NODES) break
                traverse(node.getChild(i))
            }
        }

        traverse(root)
        val compactAll = compactLines.joinToString("\n")
        val compactInteractive = if (interactiveLines.isNotEmpty()) {
            interactiveLines.joinToString("\n")
        } else {
            compactLines.take(18).joinToString("\n")
        }
        return CapturedUiTree(currentPkg, nodesArray, nodeMap, compactAll, compactInteractive)
    }
}
